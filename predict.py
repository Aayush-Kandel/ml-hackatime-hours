from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent

CAT_COLS = [
    "commit_cadence",
    "primary_language",
    "framework",
    "hosting_type",
    "project_category",
    "author_prior_projects",
    "author_account_age_years",
    "cat_x_lang",
]

BOOL_COLS = [
    "uses_game_engine",
    "has_tests",
    "has_ci_config",
    "has_dockerfile",
    "has_backend",
    "has_database",
    "has_custom_art",
    "readme_has_install_instructions",
    "has_license",
    "has_docs_folder",
    "url_is_live",
    "is_mobile_responsive",
    "has_custom_domain",
    "is_multiplayer",
    "mentions_ai_api",
    "is_clone_or_tutorial",
    "is_forked_from_template",
]

DROP_COLS = ["project_id", "hours_spent", "log_hours", "hours_bucket"]

def normalize_booleans(frame: pd.DataFrame) -> pd.DataFrame:
    bool_map = {
        True: 1.0,
        False: 0.0,
        "True": 1.0,
        "False": 0.0,
        "true": 1.0,
        "false": 0.0,
        1: 1.0,
        0: 0.0,
        1.0: 1.0,
        0.0: 0.0,
    }

    for col in BOOL_COLS:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col].map(bool_map), errors="coerce")
    return frame

def build_features(tr: pd.DataFrame, te: pd.DataFrame):
    n_train = len(tr)
    full = pd.concat([tr, te], axis=0, ignore_index=True)
    X = full.drop(columns=[c for c in DROP_COLS if c in full.columns]).copy()
    X = normalize_booleans(X)

    #informative missingers flags (missing = absent artifact or unmeasurable)

    X["has_git_history"] = X["num_commits"].notna().astype(float)
    X["has_readme_flag"] = (X["readme_word_count"].fillna(0.0) > 0).astype(float)
    X["has_live_metrics"] = X["page_weight_kb"].notna().astype(float)
    X["has_framework_flag"] = (X["framework"].notna() & (X["framework"].astype(str) != "none")).astype(float)

    #per-author normalization

    authors = X["num_commit_authors"].fillna(1.0).clip(lower=1.0)
    X["loc_per_author"] = X["lines_of_code"] / authors
    X["commit_per_author"] = X["num_commits"] / authors
    X["active_days_per_author"] = X["lines_added_total"] / authors

    #originality

    clone_pen = 1.0-0.5 * X["is_clone_or_tutorial"].fillna(0.0)
    fork_pen = 1.0-0.5 * X["is_forked_from_template"].fillna(0.0)
    orig_factor = clone_pen*fork_pen
    X["orig_factor"] = orig_factor
    X["effective_loc"] = X["lines_of_code"] * orig_factor
    X["effective_commits"] = X["num_commits"] * orig_factor
    X["iterative_loc"] = X["lines_of_code"] * (1.0 - X["pct_code_in_first_commit"].fillna(0.0))
    X["effective_iterative_loc"] = X["iterative_loc"] * orig_factor

    #velocity, commit rythm & anti-inflamation ratios

    X["loc_per_commit"] = X["lines_of_code"] / (X["num_commits"] + 1.0)
    X["loc_per_active_day"] = X["lines_of_code"] / (X["active_commit_days"] + 1.0)
    X["commit_per_active_day"] = X["num_of_code"] / (X["active_commit_days"] + 1.0)
    X["active_day_ratio"] = X["active_commit_days"] / (X["project_span_days"])
    X["net_lines"] = X["lines_added_total"] - X["lines_deleted_total"]
    X["churn_volume"] = X["lines_added_total"] + X["lines_deleted_total"]
    X["added_per_loc"] = X["lines_added_total"] / (X["lines_of_code"] + 1.0)
    X["single_commit_dump_ratio"] = X["max_lines_in_one_commit"] / (X["lines_added_total"] + 1.0)
    X["median_to_max_commit"] = X["median_lines_per_commit"] / (X["max_lines_in_one_commit"] + 1.0)
    X["meaningul_commits"] = X["num_commits"] * (1.0 - X["pct_generic_commit_msgs"].fillna(0.0))
    X["late_night_commits"] = X["pct_commits_late_nights"].fillna(0.0) * X["num_commits"].fillna(0.0)
    X["weekend_commits"] = X["pct_commits_weekend"].fillna(0.0) * X["num_commits"].fillna(0.0)
    X["commit_effort_score"] = X["active_commit_days"] * np.log1p(X["num_commits"].clip(lower=0.0))

    #codebase architecture

    X["code_per_file"] = X["lines_of_code"] / (X["num_source_files"] + 1.0)
    X["files_per_dir"] = X["num_source_files"] / (X["num_directories"] + 1.0)
    X["files_per_dir"] = X["num_source_files"] / (X["num_directories"] + 1.0)
    X["deps_per_file"] = X["num_dependencies"] / (X["num_source_files"] + 1.0)
    X["comment_lines_est"] = X["lines_of_code"] * X["comment_line_ratio"].fillna(0.0)

    X["total_assets"] = (
        X["num_image_files"].fillna(0.0)
        + X["num_audio_files"].fillna(0.0)
        + X["num_3d_model_files"].fillna(0.0)
        + X["num_font_files"].fillna(0.0)
    )

    X["custom_asset_mb"] = X["asset_size_mb"].fillna(0.0) * X[
        "has_custom_art"
    ].fillna(0.0)
    X["readme_richness"] = (
        X["readme_num_headings"].fillna(0.0)
        + X["readme_num_images"].fillna(0.0)
        + X["readme_num_code_blocks"].fillna(0.0)
    )
    X["social_engagement"] = (
        X["stars"].fillna(0.0)
        + X["forks"].fillna(0.0)
        + X["num_issues"].fillna(0.0)
        + X["num_pull_requests"].fillna(0.0)
        + X["num_releases"].fillna(0.0)
    )
    infra_cols = [
        "has_tests",
        "has_ci_config",
        "has_dockerfile",
        "has_backend",
        "has_database",
        "has_license",
        "has_docs_folder",
        "has_custom_domain",
        "is_mobile_responsive",
    ]
    X["infra_score"] = X[infra_cols].fillna(0.0).sum(axis=1)

    #explicit log1p features for heavy-tailed counts
    for col in [
        "lines_of_code",
        "num_commits",
        "active_commit_days",
        "project_span_days",
        "lines_added_total",
        "asset_size_mb",
        "readme_word_count",
        "page_weight_kb",
    ]:
        if col in X.columns:
            X[f"log1p_{col}"] = np.log1p(X[col].clip(lower=0.0))

    #clean categoricals

    base_cats = [c for c in CAT_COLS if c != "cat_x_lang"]
    for col in base_cats:
        if col in X.columns:
            X[col] = pd.Series(
                X[col].fillna("missing").astype(str).tolist(),
                index=X.index,
                dtype=object,
            )
    X["cat_x_lang"] = pd.Series(
        (
            X["project_category"].astype(str) + "__" + X["primary_language"].astype(str)
        ).tolist(),
        index=X.index,
        dtype=object,
    )

    #group-relative benchmark

    for grp in ["primary_language", "project_category"]:
        med_loc = X.groupby(grp)["lines_of_code"].transform("median")
        X[f"loc_ratio_vs_{grp}"] = X["lines_of_code"] / (med_loc + 1.0)
        med_com = X.groupby(grp)["num_commits"].transform("median")
        X[f"commits_ratio_vs_{grp}"] = X["num_commits"] / (med_com + 1.0)
        med_days = X.groupby(grp)["active_commit_days"].transform("median")
        X[f"days_ratio_vs_{grp}"] = X["active_commit_days"] / (med_days + 1.0)

        X_cb = X.copy()
        X_al = X.copy()
        for col in CAT_COLS:
            if col in X_al.columns:
                X_al[col] = pd.Categorical(X_al[col])

        return(
            X_cb.iloc[:n_train].reset_index(drop=True),
            X_cb.iloc[n_train:].reset_index(drop=True),
            X_al.iloc[:n_train].reset_index(drop=True),
            X_al.iloc[n_train:].reset_index(drop=True),
        )

    def add_oof_target_encoding(
            X_tr_cb: pd.DataFrame,
            X_te_cb: pd.DataFrame,
            X_tr_al: pd.DataFrame,
            X_te_al: pd.DataFrame,
            y_log: np.ndarray,
            splits: list,
            smooth: float = 15.0,
    ) -> None:
        te_cols = [
            "primary_language",
            "framework",
            "project_category",
            "hosting_type",
            "cat_x_lang",
        ]

        global_mean = float(np.mean(y_log))
        for col in te_cols:
            oof_te = np.full(len(X_tr_cb), global_mean, dtype=float)
        for tr_idx, va_idx in splits:
            s_cat = X_tr_cb[col].iloc[tr_idx]
            s_y = pd.Series(y_log[tr_idx], index=s_cat.index)
            stats = s_y.groupby(s_cat).agg(["count", "mean"])
            enc = (stats["count"] * stats["mean"] + smooth * global_mean) / (
                stats["count"] + smooth
            )
            oof_te[va_idx] = X_tr_cb[col].iloc[va_idx].map(enc).fillna(global_mean).values

        full_cat = X_tr_cb[col]
        full_y = pd.Series(y_log, index=full_cat.index)
        full_stats = full_y.groupby(full_cat).agg(["count", "mean"])
        full_enc = (
            full_stats["count"] * full_stats["mean"] + smooth * global_mean
        ) / (full_status["count"] + smooth)
        te_vals = X_te_cb[col].map(full_enc).fillna(global_mean).values

        feat_name = f"te_{col}"
        X_tr_cb[feat_name] = oof_te
        X_te_cb[feat_name] = te_vals
        X_tr_al[feat_name] = oof_te
        X_te_al[feat_name] = te_vals