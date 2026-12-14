"""Zero-copy mathematically equivalent acceleration of Microsoft Qlib's DEnsembleModel (GBM base),
plus portable model-bundle serialization for live 09:45 inference.

Attribution:
  Subclasses and optimizes `qlib.contrib.model.double_ensemble.DEnsembleModel` from Microsoft Qlib
  (https://github.com/microsoft/qlib), licensed under the MIT License
  (Copyright (c) Microsoft Corporation). See THIRD_PARTY_NOTICES.md for the full license text.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT


def _ensure_qlib_importable() -> None:
    try:
        import qlib  # noqa: F401
        return
    except ImportError:
        vendor_qlib = PROJECT_ROOT / "vendor" / "qlib"
        if vendor_qlib.exists() and str(vendor_qlib) not in sys.path:
            sys.path.insert(0, str(vendor_qlib))


_ensure_qlib_importable()
from qlib.contrib.model.double_ensemble import DEnsembleModel  # noqa: E402
from qlib.data.dataset import DatasetH  # noqa: E402
from qlib.data.dataset.handler import DataHandlerLP  # noqa: E402
from qlib.data.dataset.loader import StaticDataLoader  # noqa: E402


class FastDEnsembleModel(DEnsembleModel):
    """Drop-in zero-copy subclass of DEnsembleModel preserving exact RNG sequence and numerical parity."""

    def _num_threads(self) -> int:
        return int(self.params.get("num_threads", self.params.get("n_jobs", -1)))

    def retrieve_loss_curve(self, model, df_train, features):
        if self.base_model != "gbm":
            return super().retrieve_loss_curve(model, df_train, features)
        num_trees = model.num_trees()
        x_mat = np.ascontiguousarray(df_train["feature"].loc[:, features].to_numpy(copy=False))
        y_arr = np.squeeze(df_train["label"].to_numpy(copy=False))
        n_rows = x_mat.shape[0]
        curve = np.empty((n_rows, num_trees), dtype=np.float64)
        pred_tree = np.zeros(n_rows, dtype=np.float64)
        nt = self._num_threads()
        for i_tree in range(num_trees):
            pred_tree += model.predict(x_mat, start_iteration=i_tree, num_iteration=1, num_threads=nt)
            curve[:, i_tree] = self.get_loss(y_arr, pred_tree)
        return pd.DataFrame(curve)

    def predict_sub(self, submodel, df_data, features):
        x_mat = np.ascontiguousarray(df_data["feature"].loc[:, features].to_numpy(copy=False))
        pred = submodel.predict(x_mat, num_threads=self._num_threads())
        return pd.Series(pred, index=df_data.index)

    def feature_selection(self, df_train, loss_values):
        x_train = df_train["feature"]
        y_arr = np.squeeze(df_train["label"].to_numpy(copy=False))
        loss_arr = np.asarray(loss_values, dtype=np.float64)
        features = x_train.columns
        n_rows, n_feats = x_train.shape
        n_models = len(self.ensemble)
        nt = self._num_threads()

        sub_mats = []
        sub_feat_to_col = []
        sub_active_cols = []
        base_preds = []
        for i_s, submodel in enumerate(self.ensemble):
            sf = self.sub_features[i_s]
            mat = np.ascontiguousarray(x_train.loc[:, sf].to_numpy(copy=True))
            sub_mats.append(mat)
            sub_feat_to_col.append({f: idx for idx, f in enumerate(sf)})
            splits = submodel.feature_importance(importance_type="split")
            sub_active_cols.append({idx for idx, cnt in enumerate(splits) if cnt > 0})
            base_preds.append(np.asarray(submodel.predict(mat, num_threads=nt), dtype=np.float64))

        base_sum = np.zeros(n_rows, dtype=np.float64)
        for bp in base_preds:
            base_sum += bp

        g_values = np.zeros(n_feats, dtype=np.float64)
        for i_f, feat in enumerate(features):
            col_orig = x_train[feat].to_numpy(copy=False)
            col_perm = np.random.permutation(col_orig)

            affected = []
            for i_s in range(n_models):
                col_idx = sub_feat_to_col[i_s].get(feat)
                if col_idx is not None and col_idx in sub_active_cols[i_s]:
                    affected.append((i_s, col_idx))

            if not affected:
                g_values[i_f] = 0.0
                continue

            pred_sum = base_sum.copy()
            for i_s, col_idx in affected:
                mat = sub_mats[i_s]
                saved_col = mat[:, col_idx].copy()
                mat[:, col_idx] = col_perm
                new_pred = np.asarray(self.ensemble[i_s].predict(mat, num_threads=nt), dtype=np.float64)
                mat[:, col_idx] = saved_col
                pred_sum += new_pred - base_preds[i_s]

            pred_ens = pred_sum / n_models
            loss_feat = self.get_loss(y_arr, pred_ens)
            diff = loss_feat - loss_arr
            g_values[i_f] = float(np.mean(diff) / (np.std(diff) + 1e-7))

        g = pd.DataFrame({"g_value": g_values})
        g["g_value"] = g["g_value"].replace(np.nan, 0.0)
        g["bins"] = pd.cut(g["g_value"], self.bins_fs)

        res_feat = []
        sorted_bins = sorted(g["bins"].unique(), reverse=True)
        for i_b, b in enumerate(sorted_bins):
            b_feat = features[g["bins"] == b]
            num_feat = int(np.ceil(self.sample_ratios[i_b] * len(b_feat)))
            res_feat = res_feat + np.random.choice(b_feat, size=num_feat, replace=False).tolist()
        return pd.Index(set(res_feat))


def build_qlib_dataset(
    feat_df: pd.DataFrame,
    y_series: pd.Series,
    unbuyable: pd.Series,
    avail_map: pd.Series,
    train_seg: tuple[str, str],
    valid_seg: tuple[str, str],
    test_seg: tuple[str, str],
) -> tuple[DatasetH, dict[str, float]]:
    """Build strictly causal Qlib DatasetH with horizon purging, buyable masking, and Train-only medians.

    Returns (dataset, train_medians_dict).
    """
    idx = feat_df.index
    dts = idx.get_level_values(0)
    avail_dt = pd.Series(avail_map.reindex(dts).to_numpy(), index=idx)

    tr_end = pd.Timestamp(train_seg[1])
    va_end = pd.Timestamp(valid_seg[1])

    tr_mask = (dts >= pd.Timestamp(train_seg[0])) & (dts <= tr_end)
    va_mask = (dts >= pd.Timestamp(valid_seg[0])) & (dts <= va_end)
    te_mask = (dts >= pd.Timestamp(test_seg[0])) & (dts <= pd.Timestamp(test_seg[1]))

    tr_ok = tr_mask & avail_dt.le(tr_end).to_numpy()
    va_ok = va_mask & avail_dt.le(va_end).to_numpy()
    learn_mask = tr_mask | va_mask

    feat_names = list(feat_df.columns)
    X_all = feat_df.to_numpy(dtype=np.float32, copy=True)
    train_medians: dict[str, float] = {}
    for col_i, col_name in enumerate(feat_names):
        feature = X_all[:, col_i]
        missing = ~np.isfinite(feature)
        observed = feature[tr_mask & ~missing]
        med = float(np.median(observed)) if len(observed) else 0.0
        train_medians[col_name] = med
        feature[missing] = med

    y_raw = y_series.reindex(idx).to_numpy(dtype=np.float32, copy=True)
    unbuy = unbuyable.reindex(idx).fillna(1).to_numpy(dtype=np.int8)

    y_clean = y_raw.copy()
    invalid_learn = (tr_mask & ~tr_ok) | (va_mask & ~va_ok) | (learn_mask & (unbuy >= 1))
    y_clean[invalid_learn] = np.nan

    cols_mi = pd.MultiIndex.from_tuples([("feature", c) for c in feat_names] + [("label", "LABEL0")])

    learn_df = pd.DataFrame(
        np.column_stack([X_all[learn_mask], y_clean[learn_mask]]),
        index=idx[learn_mask],
        columns=cols_mi,
    )
    lbl = learn_df[("label", "LABEL0")]
    learn_df[("label", "LABEL0")] = (lbl - lbl.groupby(level=0).transform("mean")) / (
        lbl.groupby(level=0).transform("std") + 1e-12
    )
    learn_df = learn_df[learn_df[("label", "LABEL0")].notna()].copy()

    infer_mask = va_mask | te_mask
    infer_df = pd.DataFrame(
        np.column_stack([X_all[infer_mask], y_raw[infer_mask]]),
        index=idx[infer_mask],
        columns=cols_mi,
    )
    handler = DataHandlerLP(
        instruments=None,
        data_loader=StaticDataLoader(config=pd.DataFrame()),
        learn_processors=[],
        infer_processors=[],
    )
    handler._learn = learn_df
    handler._infer = infer_df
    handler._data = infer_df
    ds = DatasetH(handler=handler, segments={"train": train_seg, "valid": valid_seg, "test": test_seg})
    return ds, train_medians


def fit_flagship_de(
    ds: DatasetH,
    *,
    threads: int = 8,
    epochs: int = 28,
    num_models: int = 3,
    seed: int = 42,
    lambda_l1: float = 205.6999,
    lambda_l2: float = 580.9768,
    max_depth: int = 8,
    num_leaves: int = 210,
) -> FastDEnsembleModel:
    """Fit locked-hyperparameter Flagship FastDEnsembleModel (exact parity with verified Stage 4/5)."""
    np.random.seed(seed)
    model = FastDEnsembleModel(
        base_model="gbm",
        loss="mse",
        num_models=num_models,
        enable_sr=True,
        enable_fs=True,
        alpha1=1,
        alpha2=1,
        bins_sr=10,
        bins_fs=5,
        decay=0.5,
        sample_ratios=[0.8, 0.7, 0.6, 0.5, 0.4],
        sub_weights=[1] * num_models,
        epochs=epochs,
        colsample_bytree=0.8879,
        learning_rate=0.2,
        subsample=0.8789,
        lambda_l1=lambda_l1,
        lambda_l2=lambda_l2,
        max_depth=max_depth,
        num_leaves=num_leaves,
        num_threads=threads,
        verbosity=-1,
        seed=seed,
    )
    model.fit(ds)
    return model


@dataclass
class FoldModelBundle:
    """Portable inference bundle containing trained 1d/3d/5d FastDEnsemble boosters, feature schema, and medians."""

    fold_year: int
    feature_cols: list[str]
    selected_minute_cols: list[str]
    train_medians: dict[str, float]
    horizon_models: dict[str, dict[str, Any]]  # {"1d": {"boosters": [...], "sub_features": [...], "sub_weights": [...]}}
    blend_weights: tuple[float, float, float] = (0.50, 0.30, 0.20)

    def predict_horizon(self, feat_df: pd.DataFrame, horizon: str, num_threads: int = 4) -> pd.Series:
        """Predict raw cross-sectional score for one horizon ('1d', '3d', or '5d') on a single-date or multi-date frame."""
        if horizon not in self.horizon_models:
            raise KeyError(f"Horizon '{horizon}' missing from bundle (available: {list(self.horizon_models)})")
        missing_cols = [c for c in self.feature_cols if c not in feat_df.columns]
        if missing_cols:
            raise ValueError(f"Input feature DataFrame missing {len(missing_cols)} required columns: {missing_cols[:8]}")

        work = feat_df[self.feature_cols].astype(np.float32).copy()
        for col in self.feature_cols:
            arr = work[col].to_numpy(copy=True)
            bad = ~np.isfinite(arr)
            if bad.any():
                arr[bad] = self.train_medians.get(col, 0.0)
                work[col] = arr

        spec = self.horizon_models[horizon]
        boosters = spec["boosters"]
        sub_features = spec["sub_features"]
        sub_weights = spec["sub_weights"]
        w_sum = float(sum(sub_weights))

        pred = np.zeros(len(work), dtype=np.float64)
        for booster, sf, sw in zip(boosters, sub_features, sub_weights):
            x_mat = np.ascontiguousarray(work.loc[:, sf].to_numpy(dtype=np.float32, copy=False))
            pred += (float(sw) / w_sum) * np.asarray(booster.predict(x_mat, num_threads=num_threads), dtype=np.float64)
        return pd.Series(pred.astype(np.float32), index=feat_df.index, name=f"score_{horizon}")

    def predict_blended(
        self,
        feat_df: pd.DataFrame,
        weights: tuple[float, float, float] | None = None,
        num_threads: int = 4,
    ) -> pd.DataFrame:
        """Score 1d, 3d, 5d horizons, cross-sectionally z-score each, and return blended alpha DataFrame."""
        w1, w3, w5 = weights or self.blend_weights
        p1 = self.predict_horizon(feat_df, "1d", num_threads=num_threads)
        p3 = self.predict_horizon(feat_df, "3d", num_threads=num_threads)
        p5 = self.predict_horizon(feat_df, "5d", num_threads=num_threads)

        def _z(s: pd.Series) -> pd.Series:
            if isinstance(s.index, pd.MultiIndex) and s.index.nlevels >= 2:
                g = s.groupby(level=0)
                return ((s - g.transform("mean")) / (g.transform("std") + 1e-12)).astype(np.float32)
            return ((s - float(s.mean())) / (float(s.std()) + 1e-12)).astype(np.float32)

        z1, z3, z5 = _z(p1), _z(p3), _z(p5)
        blended = (w1 * z1 + w3 * z3 + w5 * z5).astype(np.float32)
        return pd.DataFrame({
            "score_1d": p1,
            "score_3d": p3,
            "score_5d": p5,
            "z_1d": z1,
            "z_3d": z3,
            "z_5d": z5,
            "score": blended,
        }, index=feat_df.index)


def save_fold_bundle(
    bundle_dir: Path,
    fold_year: int,
    feature_cols: list[str],
    selected_minute_cols: list[str],
    train_medians: dict[str, float],
    models_by_horizon: dict[str, FastDEnsembleModel],
    blend_weights: tuple[float, float, float] = (0.50, 0.30, 0.20),
) -> Path:
    """Persist trained multi-horizon FastDEnsemble boosters as native LightGBM model files + JSON metadata."""
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    horizons_meta: dict[str, Any] = {}
    for hz, model in models_by_horizon.items():
        hz_files = []
        hz_feats = []
        for idx_sub, (booster, sf) in enumerate(zip(model.ensemble, model.sub_features)):
            fname = f"lgb_{hz}_sub{idx_sub}.txt"
            booster.save_model(str(bundle_dir / fname))
            hz_files.append(fname)
            hz_feats.append(list(sf))
        horizons_meta[hz] = {
            "files": hz_files,
            "sub_features": hz_feats,
            "sub_weights": [float(w) for w in model.sub_weights],
        }

    meta = {
        "fold_year": int(fold_year),
        "feature_cols": list(feature_cols),
        "selected_minute_cols": list(selected_minute_cols),
        "train_medians": {k: float(v) for k, v in train_medians.items()},
        "blend_weights": [float(x) for x in blend_weights],
        "horizons": horizons_meta,
    }
    meta_path = bundle_dir / "bundle_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return bundle_dir


def load_fold_bundle(bundle_dir: Path) -> FoldModelBundle:
    """Load a portable FoldModelBundle saved by `save_fold_bundle`."""
    bundle_dir = Path(bundle_dir)
    meta = json.loads((bundle_dir / "bundle_meta.json").read_text(encoding="utf-8"))
    horizon_models: dict[str, dict[str, Any]] = {}
    for hz, spec in meta["horizons"].items():
        boosters = [lgb.Booster(model_file=str(bundle_dir / fname)) for fname in spec["files"]]
        horizon_models[hz] = {
            "boosters": boosters,
            "sub_features": spec["sub_features"],
            "sub_weights": spec["sub_weights"],
        }
    return FoldModelBundle(
        fold_year=int(meta["fold_year"]),
        feature_cols=list(meta["feature_cols"]),
        selected_minute_cols=list(meta["selected_minute_cols"]),
        train_medians={k: float(v) for k, v in meta["train_medians"].items()},
        horizon_models=horizon_models,
        blend_weights=tuple(float(x) for x in meta.get("blend_weights", [0.50, 0.30, 0.20])),
    )
