"""Zero-copy FastDEnsembleModel and 12-fold nested multi-horizon walk-forward training."""
from .double_ensemble import (
    FastDEnsembleModel,
    FoldModelBundle,
    build_qlib_dataset,
    fit_flagship_de,
    load_fold_bundle,
    save_fold_bundle,
)
from .walkforward import (
    blend_multi_horizon_scores,
    build_exact_multi_horizon_labels,
    cs_zscore_series,
    load_panel_master,
    run_nested_multi_horizon_walkforward,
)

__all__ = [
    "FastDEnsembleModel",
    "FoldModelBundle",
    "build_qlib_dataset",
    "fit_flagship_de",
    "save_fold_bundle",
    "load_fold_bundle",
    "load_panel_master",
    "build_exact_multi_horizon_labels",
    "cs_zscore_series",
    "blend_multi_horizon_scores",
    "run_nested_multi_horizon_walkforward",
]
