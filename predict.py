from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler, TargetEncoder
from sklearn.svm import SVR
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

TE_COLS = [
    "primary_language",
    "framework",
    "project_category",
    "hosting_type",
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

DROP_COLS = ["project_id", "hours_spent", "log_hours", "hours_bucket", "load_time_ms"]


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


def engineer_base_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()
    X = normalize_booleans(X)

    #raw missingness counts before adding derived columns
    X["n_missingness_total"] = X.isna().sum(axis=1).astype(float)
    git_cols = ["num_commits", "active_commit_days", "project_span_days", "lines_added_total"]
    live_cols = ["page_weight_kb", "num_js_files_loaded", "num_internal_pages"]
    X["n_missing_git"] = X[git_cols].isna().sum(axis=1).astype(float)
    X["n_missing_live"] = X[live_cols].isna().sum(axis=1).astype(float)

    #numeric ordinals so trees can split monotonically
    prior_map = {"0": 0.0, "1-2": 1.0, "3-5": 2.0, "6+": 3.0}
    age_map = {"<1": 0.0, "1-2": 1.0, "3-5": 2.0, "6+": 3.0}
    cadence_map = {"sporadic": 0.0, "daily": 1.0, "frequent": 2.0}
    X["author_prior_num"] = X["author_prior_projects"].map(prior_map)
    X["author_age_num"] = X["author_account_age_years"].map(age_map)
    X["commit_cadence_num"] = X["commit_cadence"].map(cadence_map)

    #informative missingness flags
    X["has_git_history"] = X["num_commits"].notna().astype(float)
    X["has_readme_flag"] = (X["readme_word_count"].fillna(0.0) > 0).astype(float)
    X["has_live_metrics"] = X["page_weight_kb"].notna().astype(float)
    X["has_framework_flag"] = (
        X["framework"].notna() & (X["framework"].astype(str) != "none")
    ).astype(float)

    #per-author normalization
    authors = X["num_commit_authors"].fillna(1.0).clip(lower=1.0)
    X["loc_per_author"] = X["lines_of_code"] / authors
    X["commits_per_author"] = X["num_commits"] / authors
    X["active_days_per_author"] = X["active_commit_days"] / authors
    X["added_per_author"] = X["lines_added_total"] / authors
    X["loc_per_exp"] = np.log1p(X["lines_of_code"].clip(lower=0.0)) / (
        X["author_prior_num"].fillna(0.0) + 1.0
    )

    #originality and boilerplate discounting
    clone_pen = 1.0 - 0.5 * X["is_clone_or_tutorial"].fillna(0.0)
    fork_pen = 1.0 - 0.5 * X["is_forked_from_template"].fillna(0.0)
    orig_factor = clone_pen * fork_pen
    X["orig_factor"] = orig_factor
    X["effective_loc"] = X["lines_of_code"] * orig_factor
    X["effective_commits"] = X["num_commits"] * orig_factor
    X["iterative_loc"] = X["lines_of_code"] * (
        1.0 - X["pct_code_in_first_commit"].fillna(0.0)
    )
    X["effective_iterative_loc"] = X["iterative_loc"] * orig_factor

    #velocity, commit rhythm, and anti-inflation ratios
    X["loc_per_commit"] = X["lines_of_code"] / (X["num_commits"] + 1.0)
    X["loc_per_active_day"] = X["lines_of_code"] / (X["active_commit_days"] + 1.0)
    X["commits_per_active_day"] = X["num_commits"] / (X["active_commit_days"] + 1.0)
    X["active_day_ratio"] = X["active_commit_days"] / (X["project_span_days"] + 1.0)
    X["net_lines"] = X["lines_added_total"] - X["lines_deleted_total"]
    X["churn_volume"] = X["lines_added_total"] + X["lines_deleted_total"]
    X["added_per_loc"] = X["lines_added_total"] / (X["lines_of_code"] + 1.0)
    X["single_commit_dump_ratio"] = X["max_lines_in_one_commit"] / (
        X["lines_added_total"] + 1.0
    )
    X["median_to_max_commit"] = X["median_lines_per_commit"] / (
        X["max_lines_in_one_commit"] + 1.0
    )
    X["meaningful_commits"] = X["num_commits"] * (
        1.0 - X["pct_generic_commit_msgs"].fillna(0.0)
    )
    X["late_night_commits"] = X["pct_commits_late_night"].fillna(0.0) * X[
        "num_commits"
    ].fillna(0.0)
    X["weekend_commits"] = X["pct_commits_weekend"].fillna(0.0) * X[
        "num_commits"
    ].fillna(0.0)

    #bayesian-smoothed commit rates so 1-commit repos dont distort ratios
    c_cnt = X["num_commits"].fillna(0.0)
    X["smooth_late_night"] = (X["late_night_commits"] + 0.5) / (c_cnt + 5.0)
    X["smooth_weekend"] = (X["weekend_commits"] + 0.5) / (c_cnt + 5.0)
    X["smooth_generic_msgs"] = (
        c_cnt * X["pct_generic_commit_msgs"].fillna(0.0) + 0.5
    ) / (c_cnt + 5.0)

    X["commit_effort_score"] = X["active_commit_days"] * np.log1p(
        X["num_commits"].clip(lower=0.0)
    )
    X["effort_log_sum"] = (
        np.log1p(X["active_commit_days"].fillna(0.0).clip(lower=0.0))
        + np.log1p(X["num_commits"].fillna(0.0).clip(lower=0.0))
        + np.log1p(X["lines_of_code"].fillna(0.0).clip(lower=0.0))
    )
    X["loc_per_span_day"] = X["lines_of_code"] / (X["project_span_days"] + 1.0)
    X["deleted_per_commit"] = X["lines_deleted_total"] / (X["num_commits"] + 1.0)
    X["churn_x_log_commits"] = X["churn_ratio"] * np.log1p(
        X["num_commits"].clip(lower=0.0)
    )
    X["msg_quality"] = X["avg_commit_msg_length"] * (
        1.0 - X["pct_generic_commit_msgs"].fillna(0.0)
    )
    X["merge_ratio"] = X["num_merge_commits"] / (X["num_commits"] + 1.0)
    X["asset_x_code"] = (
        np.log1p(X["lines_of_code"].clip(lower=0.0))
        * np.log1p(X["asset_size_mb"].clip(lower=0.0))
    )

    #description and commit-size interactions
    X["desc_plus_readme"] = X["description_word_count"] + X["readme_word_count"]
    X["desc_to_readme_ratio"] = X["description_word_count"] / (
        X["readme_word_count"] + 10.0
    )
    X["desc_per_active_day"] = X["description_word_count"] / (
        X["active_commit_days"] + 1.0
    )
    X["desc_x_days"] = np.log1p(X["description_word_count"].clip(lower=0.0)) * np.log1p(
        X["active_commit_days"].clip(lower=0.0)
    )
    X["median_x_commits"] = X["median_lines_per_commit"] * np.log1p(
        X["num_commits"].clip(lower=0.0)
    )

    #codebase architecture and engineering maturity
    X["code_per_file"] = X["lines_of_code"] / (X["num_source_files"] + 1.0)
    X["files_per_dir"] = X["num_source_files"] / (X["num_directories"] + 1.0)
    X["test_to_source_ratio"] = X["num_test_files"].fillna(0.0) / (
        X["num_source_files"] + 1.0
    )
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
        "median_lines_per_commit",
        "description_word_count",
        "asset_size_mb",
        "readme_word_count",
        "page_weight_kb",
    ]:
        if col in X.columns:
            X[f"log1p_{col}"] = np.log1p(X[col].clip(lower=0.0))

    #clean categoricals as plain python object strings for catboost and pandas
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
    return X.copy()


def build_features(tr: pd.DataFrame, te: pd.DataFrame):
    X_tr = engineer_base_features(tr)
    X_te = engineer_base_features(te)

    #group-relative benchmarks fitted strictly on train_df
    for grp in ["primary_language", "project_category", "hosting_type"]:
        for col, prefix in [
            ("lines_of_code", "loc"),
            ("num_commits", "commits"),
            ("active_commit_days", "days"),
        ]:
            global_med = float(X_tr[col].median())
            med_map = X_tr.groupby(grp)[col].median()
            X_tr[f"{prefix}_ratio_vs_{grp}"] = X_tr[col] / (
                X_tr[grp].map(med_map).fillna(global_med) + 1.0
            )
            X_te[f"{prefix}_ratio_vs_{grp}"] = X_te[col] / (
                X_te[grp].map(med_map).fillna(global_med) + 1.0
            )

    #frequency encoding fitted strictly on train_df
    for col in ["primary_language", "framework", "cat_x_lang"]:
        freq = X_tr[col].value_counts(normalize=True)
        X_tr[f"freq_{col}"] = X_tr[col].map(freq).fillna(0.0)
        X_te[f"freq_{col}"] = X_te[col].map(freq).fillna(0.0)

    #replace infinities with nan for numerical stability
    num_cols = [c for c in X_tr.columns if c not in CAT_COLS]
    X_tr[num_cols] = X_tr[num_cols].replace([np.inf, -np.inf], np.nan)
    X_te[num_cols] = X_te[num_cols].replace([np.inf, -np.inf], np.nan)

    #cap categorical cardinality for tree models
    X_al_tr = X_tr.copy()
    X_al_te = X_te.copy()
    for col in CAT_COLS:
        top_cats = X_tr[col].value_counts().head(150).index.tolist()
        categories = top_cats + ["__other__"]
        X_al_tr[col] = pd.Categorical(
            X_tr[col].where(X_tr[col].isin(top_cats), "__other__"),
            categories=categories,
        )
        X_al_te[col] = pd.Categorical(
            X_te[col].where(X_te[col].isin(top_cats), "__other__"),
            categories=categories,
        )

    return (
        X_tr.reset_index(drop=True),
        X_te.reset_index(drop=True),
        X_al_tr.reset_index(drop=True),
        X_al_te.reset_index(drop=True),
    )


def find_best_weights(oof_matrix: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(42)
    n_models = oof_matrix.shape[1]
    min_h = float(np.min(y_true))
    candidates = np.vstack(
        [
            np.ones(n_models) / n_models,
            np.eye(n_models),
            rng.dirichlet(np.ones(n_models), size=8000),
        ]
    )

    best_w = candidates[0]
    best_score = float("inf")
    for w in candidates:
        preds = np.clip(np.expm1(oof_matrix @ w), min_h, 140.7)
        score = root_mean_squared_log_error(y_true, preds)
        if score < best_score:
            best_score = score
            best_w = w

    #local coordinate refinement around best simplex weights
    for scale in (0.05, 0.015, 0.004):
        noise = rng.normal(0.0, scale, size=(1200, n_models))
        local = np.clip(best_w + noise, 0.0, None)
        row_sums = local.sum(axis=1, keepdims=True)
        local = local / np.maximum(row_sums, 1e-12)
        for w in local:
            preds = np.clip(np.expm1(oof_matrix @ w), min_h, 140.7)
            score = root_mean_squared_log_error(y_true, preds)
            if score < best_score:
                best_score = score
                best_w = w
    return best_w


def main():
    train_path = BASE_DIR / "train.csv"
    test_path = BASE_DIR / "test.csv"

    train_df = pd.read_csv(train_path)
    if not test_path.exists():
        drop_labels = [
            c for c in ["hours_spent", "log_hours", "hours_bucket"]
            if c in train_df.columns
        ]
        test_df = train_df.drop(columns=drop_labels).head(20).copy()
    else:
        test_df = pd.read_csv(test_path)

    y_true = np.clip(train_df["hours_spent"].values.astype(float), 0.0, 140.7)
    y_log = np.log1p(y_true)
    min_h = float(np.min(y_true))

    #10 stratified folds for lower variance and better rmsle
    n_splits = 10
    bins = pd.qcut(y_log, q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    splits = list(skf.split(train_df, bins))

    X_cb_tr, X_cb_te, X_al_tr, X_al_te = build_features(train_df, test_df)

    #models: lgb, lgb_et, cat, xgb_hub, krr, svr
    n_models = 6
    oof_preds = np.zeros((len(train_df), n_models))
    test_preds = np.zeros((len(test_df), n_models))
    te_names = [f"te_{c}" for c in TE_COLS]

    for fold, (tr_idx, va_idx) in enumerate(splits):
        #fit target encoding strictly inside training folds so validation never leaks
        te = TargetEncoder(
            target_type="continuous",
            smooth="auto",
            cv=KFold(n_splits=5, shuffle=True, random_state=42 + fold),
        )
        tr_te = pd.DataFrame(
            te.fit_transform(X_cb_tr[TE_COLS].iloc[tr_idx], y_log[tr_idx]),
            columns=te_names,
            index=tr_idx,
        )
        va_te = pd.DataFrame(
            te.transform(X_cb_tr[TE_COLS].iloc[va_idx]),
            columns=te_names,
            index=va_idx,
        )
        test_te = pd.DataFrame(
            te.transform(X_cb_te[TE_COLS]),
            columns=te_names,
            index=X_cb_te.index,
        )

        X_tr_al_f = pd.concat([X_al_tr.iloc[tr_idx], tr_te], axis=1)
        X_va_al_f = pd.concat([X_al_tr.iloc[va_idx], va_te], axis=1)
        X_te_al_f = pd.concat([X_al_te, test_te], axis=1)

        X_tr_cb_f = pd.concat([X_cb_tr.iloc[tr_idx], tr_te], axis=1)
        X_va_cb_f = pd.concat([X_cb_tr.iloc[va_idx], va_te], axis=1)
        X_te_cb_f = pd.concat([X_cb_te, test_te], axis=1)

        #expressive lightgbm for low-bias diversity
        lgb = LGBMRegressor(
            n_estimators=2500,
            learning_rate=0.02,
            num_leaves=31,
            min_child_samples=20,
            colsample_bytree=0.75,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=0.5,
            reg_lambda=1.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        lgb.fit(
            X_tr_al_f,
            y_log[tr_idx],
            eval_X=X_va_al_f,
            eval_y=y_log[va_idx],
            callbacks=[early_stopping(120, verbose=False)],
        )
        oof_preds[va_idx, 0] = lgb.predict(X_va_al_f)
        test_preds[:, 0] += lgb.predict(X_te_al_f) / n_splits

        #extra trees lightgbm for noisy columns
        lgb_et = LGBMRegressor(
            n_estimators=2500,
            learning_rate=0.02,
            num_leaves=23,
            min_child_samples=30,
            extra_trees=True,
            colsample_bytree=0.5,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=1.5,
            reg_lambda=5.0,
            random_state=142 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        lgb_et.fit(
            X_tr_al_f,
            y_log[tr_idx],
            eval_X=X_va_al_f,
            eval_y=y_log[va_idx],
            callbacks=[early_stopping(120, verbose=False)],
        )
        oof_preds[va_idx, 1] = lgb_et.predict(X_va_al_f)
        test_preds[:, 1] += lgb_et.predict(X_te_al_f) / n_splits

        #catboost with native categorical handling
        cat = CatBoostRegressor(
            iterations=2500,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=5.0,
            max_ctr_complexity=2,
            cat_features=CAT_COLS,
            random_seed=42 + fold,
            thread_count=-1,
            verbose=0,
        )
        cat.fit(
            X_tr_cb_f,
            y_log[tr_idx],
            eval_set=(X_va_cb_f, y_log[va_idx]),
            early_stopping_rounds=120,
        )
        oof_preds[va_idx, 2] = cat.predict(X_va_cb_f)
        test_preds[:, 2] += cat.predict(X_te_cb_f) / n_splits

        #pseudo-huber xgboost for outlier-robust tree diversity
        xgb = XGBRegressor(
            objective="reg:pseudohubererror",
            n_estimators=2500,
            learning_rate=0.02,
            max_depth=5,
            min_child_weight=5,
            colsample_bytree=0.6,
            subsample=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            enable_categorical=True,
            tree_method="hist",
            early_stopping_rounds=120,
            random_state=42 + fold,
            n_jobs=-1,
        )
        xgb.fit(
            X_tr_al_f,
            y_log[tr_idx],
            eval_set=[(X_va_al_f, y_log[va_idx])],
            verbose=False,
        )
        oof_preds[va_idx, 3] = xgb.predict(X_va_al_f)
        test_preds[:, 3] += xgb.predict(X_te_al_f) / n_splits

        #shared quantile-normal and one-hot preprocessing for kernel models
        num_f = [c for c in X_tr_al_f.columns if c not in CAT_COLS]
        pre = ColumnTransformer(
            [
                (
                    "num",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="median")),
                            ("qt", QuantileTransformer(n_quantiles=400, output_distribution="normal", random_state=42 + fold)),
                            ("sc", StandardScaler()),
                        ]
                    ),
                    num_f,
                ),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", min_frequency=15, sparse_output=False),
                    CAT_COLS,
                ),
            ]
        )
        X_tr_nn = pre.fit_transform(X_tr_al_f)
        X_va_nn = pre.transform(X_va_al_f)
        X_te_nn = pre.transform(X_te_al_f)

        #rbf kernel ridge directly minimizes l2 loss in log space
        gamma_scale = 1.0 / (X_tr_nn.shape[1] * float(X_tr_nn.var()))
        krr = KernelRidge(alpha=1.5, kernel="rbf", gamma=gamma_scale)
        krr.fit(X_tr_nn, y_log[tr_idx])
        oof_preds[va_idx, 4] = krr.predict(X_va_nn)
        test_preds[:, 4] += krr.predict(X_te_nn) / n_splits
        del krr

        #rbf kernel svr on quantile-normalized features for smooth non-tree diversity
        svr = SVR(kernel="rbf", C=1.5, epsilon=0.1, cache_size=500)
        svr.fit(X_tr_nn, y_log[tr_idx])
        oof_preds[va_idx, 5] = svr.predict(X_va_nn)
        test_preds[:, 5] += svr.predict(X_te_nn) / n_splits

        print(f"Finished fold {fold + 1}/{n_splits}", flush=True)

    weights = find_best_weights(oof_preds, y_true)
    blend_oof = np.clip(np.expm1(oof_preds @ weights), min_h, 140.7)
    cv_rmsle = root_mean_squared_log_error(y_true, blend_oof)

    names = ["LGB", "LGB_ET", "CAT", "XGB_HUB", "KRR", "SVR"]
    for i, name in enumerate(names):
        m_score = root_mean_squared_log_error(
            y_true, np.clip(np.expm1(oof_preds[:, i]), min_h, 140.7)
        )
        print(f"{name:7s} OOF RMSLE: {m_score:.5f} | weight: {weights[i]:.3f}")

    final_hours = np.clip(np.expm1(test_preds @ weights), min_h, 140.7)
    final_hours = np.nan_to_num(final_hours, nan=float(np.median(y_true)))

    out = pd.DataFrame(
        {
            "project_id": test_df["project_id"].values,
            "hours_spent": np.round(final_hours, 4),
        }
    )
    out.to_csv(BASE_DIR / "predictions.csv", index=False)

    print(f"{n_splits}-Fold Blended CV RMSLE: {cv_rmsle:.5f}")
    print(f"Wrote {len(out)} rows to predictions.csv")


if __name__ == "__main__":
    main()