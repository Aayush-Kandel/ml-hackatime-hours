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
    