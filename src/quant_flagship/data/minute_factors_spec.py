"""Authoritative catalog and metadata specification for the 108 v2 minute factors."""
import json
from pathlib import Path

# Tuple format (12 fields):
# (id, name, module, subfamily, macro_dimension, primitive, agg, window, min_periods, lit_direction, cutoff_1445, require_today_finite)
FACTOR_SPECS = [
    # --- Group V: v1 Baseline Anchors (3) ---
    ("V01", "neg_pv_corr_20", "V1_Baseline", "pv_corr", "D2_event_reaction", "p_neg_corr", "mean", 20, 16, 1, True, True),
    ("V02", "neg_rsj_5", "V1_Baseline", "semivariance", "D5_jump_moments", "p_neg_rsj", "mean", 5, 4, 1, True, True),
    ("V03", "volume_1030_1100_20", "V1_Baseline", "session_vol", "D1_time_rhythm", "p_vol_1030_1100", "mean", 20, 16, 1, True, True),

    # --- Module A: DolphinDB 31 Minute-Bar Main Library (31) ---
    ("A01", "ddb_illiq_shortcut_20", "A_DolphinDB31", "path_liquidity", "D4_path_liquidity", "p_illiq_shortcut", "mean", 20, 16, 1, True, True),
    ("A02", "ddb_consist_buy_20", "A_DolphinDB31", "consistent_trade", "D4_path_liquidity", "p_consist_buy", "mean", 20, 16, 0, True, True),
    ("A03", "ddb_consist_vol_20", "A_DolphinDB31", "consistent_trade", "D4_path_liquidity", "p_consist_vol", "mean", 20, 16, -1, True, True),
    ("A04", "ddb_corr_absret_amt_20", "A_DolphinDB31", "pv_lead_lag", "D2_event_reaction", "p_corr_absret_amt", "mean", 20, 16, -1, True, True),
    ("A05", "ddb_corr_absret_lagamt_20", "A_DolphinDB31", "pv_lead_lag", "D2_event_reaction", "p_corr_absret_lagamt", "mean", 20, 16, -1, True, True),
    ("A06", "ddb_corr_lagabsret_amt_20", "A_DolphinDB31", "pv_lead_lag", "D2_event_reaction", "p_corr_lagabsret_amt", "mean", 20, 16, -1, True, True),
    ("A07", "ddb_corr_absret_lagadjamt_20", "A_DolphinDB31", "pv_lead_lag", "D2_event_reaction", "p_corr_absret_lagadjamt", "mean", 20, 16, -1, True, True),
    ("A08", "ddb_corr_lagabsret_adjamt_20", "A_DolphinDB31", "pv_lead_lag", "D2_event_reaction", "p_corr_lagabsret_adjamt", "mean", 20, 16, -1, True, True),
    ("A09", "ddb_vol_tide_rate_20", "A_DolphinDB31", "volume_peaks", "D1_time_rhythm", "p_vol_tide_rate", "mean", 20, 8, -1, True, False),
    ("A10", "ddb_vol_peak_cnt_20", "A_DolphinDB31", "volume_peaks", "D1_time_rhythm", "p_vol_peak_cnt", "mean", 20, 16, 1, True, True),
    ("A11", "ddb_fall_center_dev_20", "A_DolphinDB31", "time_gravity", "D1_time_rhythm", "p_fall_center_dev", "mean", 20, 16, 1, True, True),
    ("A12", "ddb_amt_entropy_20", "A_DolphinDB31", "concentration", "D1_time_rhythm", "p_amt_entropy", "mean", 20, 16, 1, True, True),
    ("A13", "ddb_single_amt_entropy_20", "A_DolphinDB31", "concentration", "D3_chip_price_dist", "p_single_amt_entropy", "mean", 20, 16, -1, True, True),
    ("A14", "ddb_patv_20", "A_DolphinDB31", "abnormal_volume", "D2_event_reaction", "p_patv", "mean", 20, 16, -1, True, True),
    ("A15", "ddb_flash_ret_20", "A_DolphinDB31", "surge_reaction", "D2_event_reaction", "p_flash_ret", "mean", 20, 16, -1, True, True),
    ("A16", "ddb_flash_vol_20", "A_DolphinDB31", "surge_reaction", "D2_event_reaction", "p_flash_vol", "mean", 20, 16, -1, True, True),
    ("A17", "ddb_noon_canopy_20", "A_DolphinDB31", "intraday_ols", "D2_event_reaction", "p_noon_canopy", "mean", 20, 16, -1, True, True),
    ("A18", "ddb_dawn_fog_20", "A_DolphinDB31", "intraday_ols", "D2_event_reaction", "p_dawn_fog", "mean", 20, 16, -1, True, True),
    ("A19", "ddb_resilience_cov_20", "A_DolphinDB31", "vol_regime", "D5_jump_moments", "p_resilience_cov", "mean", 20, 16, -1, True, True),
    ("A20", "ddb_peak_climb_cov_20", "A_DolphinDB31", "vol_regime", "D5_jump_moments", "p_peak_climb_cov", "mean", 20, 12, 1, True, False),
    ("A21", "ddb_act_prop_t_20", "A_DolphinDB31", "active_proxy", "D2_event_reaction", "p_act_prop_t", "mean", 20, 16, -1, True, True),
    ("A22", "ddb_act_prop_norm_20", "A_DolphinDB31", "active_proxy", "D2_event_reaction", "p_act_prop_norm", "mean", 20, 16, -1, True, True),
    ("A23", "ddb_act_prop_naive_20", "A_DolphinDB31", "active_proxy", "D2_event_reaction", "p_act_prop_naive", "mean", 20, 16, -1, True, True),
    ("A24", "ddb_act_prop_unif_vwar_20", "A_DolphinDB31", "active_proxy", "D2_event_reaction", "p_act_prop_unif", "mean", 20, 16, -1, True, True),
    ("A25", "ddb_fuzzy_amt_ratio_20", "A_DolphinDB31", "ambiguity", "D5_jump_moments", "p_fuzzy_amt_ratio", "mean", 20, 16, -1, True, True),
    ("A26", "ddb_fuzzy_vol_ratio_20", "A_DolphinDB31", "ambiguity", "D5_jump_moments", "p_fuzzy_vol_ratio", "mean", 20, 16, -1, True, True),
    ("A27", "ddb_adj_fuzzy_spread_20", "A_DolphinDB31", "ambiguity", "D5_jump_moments", "p_fuzzy_spread", "adj_fuzzy_mean", 20, 16, 0, True, True),
    ("A28", "ddb_fuzzy_amt_corr_20", "A_DolphinDB31", "ambiguity", "D5_jump_moments", "p_fuzzy_amt_corr", "mean", 20, 16, -1, True, True),
    ("A29", "ddb_vsa_p_low2max_20", "A_DolphinDB31", "vsa_profile", "D3_chip_price_dist", "p_vsa_low2max", "mean", 20, 16, 1, True, True),
    ("A30", "ddb_vsa_b_high2min_20", "A_DolphinDB31", "vsa_profile", "D3_chip_price_dist", "p_vsa_high2min", "mean", 20, 16, -1, True, True),
    ("A31", "ddb_vsa_low2close_20", "A_DolphinDB31", "vsa_profile", "D3_chip_price_dist", "p_vsa_low2close", "mean", 20, 16, 1, True, True),

    # --- Module B: Core Multi-Source Supplements (24) ---
    ("B01", "ky_smart_money_q", "B_CoreSupp", "smart_money", "D2_event_reaction", "p_smart_money_q", "direct", 1, 1, -1, True, True),
    ("B02", "ky_smart_money_s3", "B_CoreSupp", "smart_money", "D2_event_reaction", "p_smart_money_s3", "direct", 1, 1, -1, True, True),
    ("B03", "ky_extreme_ret_1_20", "B_CoreSupp", "extreme_event", "D2_event_reaction", "p_extreme_ret_1", "mean", 20, 16, -1, True, True),
    ("B04", "ky_extreme_ret_prev1_20", "B_CoreSupp", "extreme_event", "D2_event_reaction", "p_extreme_ret_prev1", "mean", 20, 10, -1, True, False),
    ("B05", "ky_err", "B_CoreSupp", "extreme_event", "D2_event_reaction", "p_extreme_ret_1", "rank_sum_err", 20, 16, -1, True, False),
    ("B06", "ky_extreme_post20m_ret_20", "B_CoreSupp", "extreme_event", "D2_event_reaction", "p_extreme_post20m_ret", "mean", 20, 12, 1, True, False),
    ("B07", "ky_tgd_20", "B_CoreSupp", "time_gravity", "D1_time_rhythm", "p_ky_tgd", "mean", 20, 16, 1, True, True),
    ("B08", "ky_zero_ret_cnt_20", "B_CoreSupp", "price_stickiness", "D4_path_liquidity", "p_zero_ret_ratio", "mean", 20, 16, 1, True, True),
    ("B09", "ky_ovp_20", "B_CoreSupp", "session_return", "D1_time_rhythm", "p_ovp_diff", "sum", 20, 16, 1, True, True),
    ("B10", "ky_ret_seg7_20", "B_CoreSupp", "session_return", "D1_time_rhythm", "p_ret_seg7", "mean", 20, 16, -1, True, True),
    ("B11", "bq_trend_str_day_20", "B_CoreSupp", "trend_efficiency", "D4_path_liquidity", "p_trend_str_day", "mean", 20, 16, -1, True, True),
    ("B12", "bq_trend_str_am30_20", "B_CoreSupp", "trend_efficiency", "D4_path_liquidity", "p_trend_str_am30", "mean", 20, 16, -1, True, True),
    ("B13", "bq_trend_str_pm30_20", "B_CoreSupp", "trend_efficiency", "D4_path_liquidity", "p_trend_str_pm30", "mean", 20, 16, -1, True, True),
    ("B14", "bq_auction_vol_ratio_20", "B_CoreSupp", "session_vol", "D1_time_rhythm", "p_auction_vol_ratio", "mean", 20, 16, 1, True, True),
    ("B15", "bq_real_skew_am30_20", "B_CoreSupp", "higher_moments", "D5_jump_moments", "p_real_skew_am30", "mean", 20, 16, -1, True, True),
    ("B16", "bq_vol_kurt_5m_20", "B_CoreSupp", "volume_moments", "D1_time_rhythm", "p_vol_kurt_5m", "mean", 20, 16, -1, True, True),
    ("B17", "fz_wait_rescue_mean_20", "B_CoreSupp", "volume_follow", "D2_event_reaction", "p_wait_rescue", "mean", 20, 12, -1, True, False),
    ("B18", "fz_wait_rescue_std_20", "B_CoreSupp", "volume_follow", "D6_second_moment", "p_wait_rescue", "std", 20, 12, -1, True, False),
    ("B19", "fz_drip_stone_20", "B_CoreSupp", "spectral_rhythm", "D1_time_rhythm", "p_drip_stone", "mean", 20, 16, 1, True, True),
    ("B20", "fz_equal_treat_vol_20", "B_CoreSupp", "surge_reaction", "D2_event_reaction", "p_equal_treat_vol", "mean", 20, 12, -1, True, False),
    ("B21", "hf_rskew_5m_20", "B_CoreSupp", "higher_moments", "D5_jump_moments", "p_rskew_5m", "mean", 20, 16, -1, True, True),
    ("B22", "hf_rkurt_5m_20", "B_CoreSupp", "higher_moments", "D5_jump_moments", "p_rkurt_5m", "mean", 20, 16, -1, True, True),
    ("B23", "hf_jump_ratio_5m_20", "B_CoreSupp", "jump_variation", "D5_jump_moments", "p_jump_ratio_5m", "mean", 20, 16, -1, True, True),
    ("B24", "hf_signed_jump_asym_5m_20", "B_CoreSupp", "jump_variation", "D5_jump_moments", "p_signed_jump_asym_5m", "mean", 20, 16, 1, True, True),

    # --- Module C: BigQuant CICC 77-Column Decoded & Broker Classics (50) ---
    ("C01", "cicc_qrs_beta_mean_20", "C_BigQuantExt", "minute_qrs", "D4_path_liquidity", "p_qrs_beta_mean", "mean", 20, 16, -1, True, True),
    ("C02", "cicc_qrs_score_20", "C_BigQuantExt", "minute_qrs", "D4_path_liquidity", "p_qrs_score", "mean", 20, 16, -1, True, True),
    ("C03", "cicc_qrs_r2_mean_20", "C_BigQuantExt", "minute_qrs", "D4_path_liquidity", "p_qrs_r2_mean", "mean", 20, 16, 1, True, True),
    ("C04", "cicc_qrs_beta_zlast_20", "C_BigQuantExt", "minute_qrs", "D4_path_liquidity", "p_qrs_beta_zlast", "mean", 20, 16, -1, True, True),
    ("C05", "cicc_mmt_between_m20", "C_BigQuantExt", "session_return", "D1_time_rhythm", "p_mmt_between", "mean", 20, 16, -1, True, True),
    ("C06", "cicc_mmt_pm_std20", "C_BigQuantExt", "session_disp", "D6_second_moment", "p_mmt_pm", "std", 20, 16, -1, True, True),
    ("C07", "cicc_mmt_last30_std20", "C_BigQuantExt", "session_disp", "D6_second_moment", "p_mmt_last30", "std", 20, 16, -1, True, True),
    ("C08", "cicc_mmt_last30_z20", "C_BigQuantExt", "session_disp", "D6_second_moment", "p_mmt_last30", "zscore", 20, 16, -1, True, True),
    ("C09", "cicc_top20_vol_ret_m20", "C_BigQuantExt", "vol_cond_ret", "D2_event_reaction", "p_top20_vol_ret", "mean", 20, 16, -1, True, True),
    ("C10", "cicc_top20_vol_ret_std20", "C_BigQuantExt", "vol_cond_disp", "D6_second_moment", "p_top20_vol_ret", "std", 20, 16, -1, True, True),
    ("C11", "cicc_bot20_vol_ret_m20", "C_BigQuantExt", "vol_cond_ret", "D2_event_reaction", "p_bot20_vol_ret", "mean", 20, 16, 1, True, True),
    ("C12", "cicc_vol_range1min_20", "C_BigQuantExt", "path_liquidity", "D4_path_liquidity", "p_vol_range1min", "mean", 20, 16, -1, True, True),
    ("C13", "cicc_vol_up_std20", "C_BigQuantExt", "vol_disp", "D6_second_moment", "p_vol_up_1m", "std", 20, 16, -1, True, True),
    ("C14", "cicc_shape_skew_std20", "C_BigQuantExt", "moment_disp", "D6_second_moment", "p_shape_skew_1m", "std", 20, 16, -1, True, True),
    ("C15", "cicc_shape_kurt_std20", "C_BigQuantExt", "moment_disp", "D6_second_moment", "p_shape_kurt_1m", "std", 20, 16, -1, True, True),
    ("C16", "cicc_shape_skratio_m20", "C_BigQuantExt", "higher_moments", "D5_jump_moments", "p_shape_skratio_1m", "mean", 20, 16, -1, True, True),
    ("C17", "cicc_shape_skew_vol_20", "C_BigQuantExt", "volume_moments", "D1_time_rhythm", "p_shape_skew_vol", "mean", 20, 16, 1, True, True),
    ("C18", "cicc_liq_amihud_1min_20", "C_BigQuantExt", "path_liquidity", "D4_path_liquidity", "p_liq_amihud_1m", "mean", 20, 16, 1, True, True),
    ("C19", "cicc_liq_closevol_z20", "C_BigQuantExt", "tail_activity", "D6_second_moment", "p_liq_closevol3m", "zscore", 20, 16, -1, True, True),
    ("C20", "cicc_liq_last_call_r_20", "C_BigQuantExt", "tail_activity", "D1_time_rhythm", "p_liq_last_call_r", "mean", 20, 16, 1, False, True),
    ("C21", "cicc_corr_prv_20", "C_BigQuantExt", "pv_signed_corr", "D2_event_reaction", "p_corr_prv", "mean", 20, 16, -1, True, True),
    ("C22", "cicc_corr_prv_std20", "C_BigQuantExt", "pv_corr_disp", "D6_second_moment", "p_corr_prv", "std", 20, 16, -1, True, True),
    ("C23", "cicc_corr_prvr_std20", "C_BigQuantExt", "pv_corr_disp", "D6_second_moment", "p_corr_prvr", "std", 20, 16, -1, True, True),
    ("C24", "cicc_corr_pvd_20", "C_BigQuantExt", "pv_lead_lag", "D2_event_reaction", "p_corr_pvd", "mean", 20, 16, -1, True, True),
    ("C25", "cicc_corr_pvl_m20", "C_BigQuantExt", "pv_lead_lag", "D2_event_reaction", "p_corr_pvl", "mean", 20, 16, -1, True, True),
    ("C26", "cicc_corr_pvl_std20", "C_BigQuantExt", "pv_corr_disp", "D6_second_moment", "p_corr_pvl", "std", 20, 16, -1, True, True),
    ("C27", "cicc_corr_pvr_20", "C_BigQuantExt", "pv_lead_lag", "D2_event_reaction", "p_corr_pvr", "mean", 20, 16, -1, True, True),
    ("C28", "cicc_doc_std_20", "C_BigQuantExt", "chip_return_dist", "D3_chip_price_dist", "p_doc_std", "mean", 20, 16, -1, True, True),
    ("C29", "cicc_doc_skew_std20", "C_BigQuantExt", "chip_return_disp", "D6_second_moment", "p_doc_skew", "std", 20, 16, -1, True, True),
    ("C30", "cicc_doc_pdf90_20", "C_BigQuantExt", "chip_return_dist", "D3_chip_price_dist", "p_doc_pdf90", "mean", 20, 16, -1, True, True),
    ("C31", "cicc_doc_pdf90_std20", "C_BigQuantExt", "chip_return_disp", "D6_second_moment", "p_doc_pdf90", "std", 20, 16, -1, True, True),
    ("C32", "cicc_doc_pdf90bi_std20", "C_BigQuantExt", "chip_return_disp", "D6_second_moment", "p_doc_pdf90bi", "std", 20, 16, -1, True, True),
    ("C33", "cicc_doc_vol10_ratio_20", "C_BigQuantExt", "chip_return_dist", "D3_chip_price_dist", "p_doc_vol10_ratio", "mean", 20, 16, 1, True, True),
    ("C34", "cicc_trade_head_std20", "C_BigQuantExt", "session_disp", "D6_second_moment", "p_trade_head_ratio", "std", 20, 16, -1, True, True),
    ("C35", "cicc_trade_top20_retratio_m20", "C_BigQuantExt", "vol_cond_ret", "D2_event_reaction", "p_trade_top20_retratio", "mean", 20, 16, -1, True, True),
    ("C36", "cicc_trade_bot20_retratio_m20", "C_BigQuantExt", "vol_cond_ret", "D2_event_reaction", "p_trade_bot20_retratio", "mean", 20, 16, 1, True, True),
    ("C37", "dw_pv_corr_std20", "C_BigQuantExt", "pv_corr_disp", "D6_second_moment", "p_neg_corr", "std", 20, 16, -1, True, True),
    ("C38", "dw_pv_corr_trend20", "C_BigQuantExt", "pv_corr_disp", "D6_second_moment", "p_pv_corr_pos", "slope", 20, 16, -1, True, True),
    ("C39", "dw_uid_vol_of_vol_20", "C_BigQuantExt", "vol_regime", "D5_jump_moments", "p_uid_vol_of_vol", "mean", 20, 16, -1, True, True),
    ("C40", "dfzq_apb_1d_20", "C_BigQuantExt", "price_position", "D3_chip_price_dist", "p_dfzq_apb", "mean", 20, 16, 1, True, True),
    ("C41", "dfzq_arpp_20", "C_BigQuantExt", "price_position", "D3_chip_price_dist", "p_dfzq_arpp", "mean", 20, 16, 1, True, True),
    ("C42", "dfzq_mild_ret_20", "C_BigQuantExt", "mild_extreme", "D2_event_reaction", "p_dfzq_mild_ret", "sum", 20, 16, 1, True, True),
    ("C43", "dfzq_extr_ret_20", "C_BigQuantExt", "mild_extreme", "D2_event_reaction", "p_dfzq_extr_ret", "sum", 20, 16, -1, True, True),
    ("C44", "cj_rev_struct_5m_20", "C_BigQuantExt", "vol_cond_ret", "D2_event_reaction", "p_cj_rev_struct", "mean", 20, 16, -1, True, True),
    ("C45", "xd_arev_pos_20", "C_BigQuantExt", "surge_reaction", "D2_event_reaction", "p_xd_arev_pos", "mean", 20, 12, -1, True, False),
    ("C46", "xd_arev_neg_20", "C_BigQuantExt", "surge_reaction", "D2_event_reaction", "p_xd_arev_neg", "mean", 20, 12, 1, True, False),
    ("C47", "ha_tail20_amt_ewma15", "C_BigQuantExt", "tail_activity", "D1_time_rhythm", "p_ha_tail20_amt", "ewma", 15, 12, -1, True, True),
    ("C48", "fz_vol_game_ret_20", "C_BigQuantExt", "long_short_game", "D3_chip_price_dist", "p_fz_vol_game_ret", "mean", 20, 16, -1, True, True),
    ("C49", "ddb_snap_vcvar_20", "C_BigQuantExt", "tail_risk", "D5_jump_moments", "p_vcvar", "mean", 20, 16, 1, True, True),
    ("C50", "ddb_snap_amt_ac1_20", "C_BigQuantExt", "volume_persistence", "D1_time_rhythm", "p_amt_ac1", "mean", 20, 16, -1, True, True),
]

assert len(FACTOR_SPECS) == 108, f"Expected 108 factors, got {len(FACTOR_SPECS)}"
FEATURES_V2 = [row[1] for row in FACTOR_SPECS]
assert len(set(FEATURES_V2)) == 108, "Duplicate factor names detected"
PRIMITIVE_COLUMNS = sorted({row[5] for row in FACTOR_SPECS} | {"p_extreme_ret_prev1"})


def catalog_dicts():
    keys = [
        "id", "name", "module", "subfamily", "macro_dimension",
        "primitive", "agg", "window", "min_periods",
        "lit_direction", "cutoff_1445", "require_today_finite",
    ]
    return [dict(zip(keys, row)) for row in FACTOR_SPECS]


def export_catalog(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(catalog_dicts(), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "configs" / "minute_factors_v2_catalog.json"
    export_catalog(target)
    print(f"Exported {len(FACTOR_SPECS)} factors ({len(PRIMITIVE_COLUMNS)} primitives) to {target}")
