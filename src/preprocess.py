"""
Shared preprocessing code for the Phishing URL Detection project (CSC365 - Programming Workshop II).

Every notebook (01 EDA, 01b visualization, 02 preprocessing, 03 regression, 04 classification)
imports from this file, so all four notebooks and the Django app (if built later) use
*exactly* the same cleaning, feature engineering and feature lists.

Dataset: "Phishing URL dataset" (Hannousse & Yahiouche, Mendeley Data, 2021).
11,430 URLs, 87 already-numeric features extracted from the URL, the page content and
third-party services (WHOIS, Google index, PageRank), balanced 50/50 between the two
classes (`status`: "phishing" / "legitimate").
"""

from pathlib import Path

import numpy as np
import pandas as pd
import tldextract
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "dataset_phishing.csv"
RESULTS_DIR = ROOT / "results"
EDA_DIR = RESULTS_DIR / "eda"
MODELS_DIR = ROOT / "models"

TARGET = "status"  # "phishing" / "legitimate" in the raw file
URL_COL = "url"
PHISHING_LABEL = "phishing"

# ---------------------------------------------------------------------------
# Columns dropped before modelling
# ---------------------------------------------------------------------------
# Found in notebook 01: every row has the exact same value, so these columns
# carry zero information for any model (a basic feature-selection step).
ZERO_VARIANCE_COLS = [
    "nb_or",
    "ratio_nullHyperlinks",
    "ratio_intRedirection",
    "ratio_intErrors",
    "submit_email",
    "sfh",
]

# The raw URL string itself is free text, not a number a model can use directly.
# The dataset's own 87 engineered columns already capture its structure
# (length, dots, hyphens, digits, ...), so we keep `url` only as a human-readable
# reference / index column and never feed it to a model.
DROP_FOR_MODELLING = [URL_COL] + ZERO_VARIANCE_COLS

# Two WHOIS-based columns use negative "sentinel" codes for "lookup failed"
# instead of a real missing-value marker (see notebook 02, Step 2).
SENTINEL_COLS = ["domain_age", "domain_registration_length"]

# Strongly right-skewed count / size features (checked with .skew() in notebook 01):
# a few URLs have values hundreds of times the median. log1p keeps the ranking but
# stops the biggest values from dominating distance-based models (KNN) and the
# correlation / scaling comparisons, the same reasoning used for `city_pop` in the
# earlier fraud-detection project.
LOG_FEATURES = [
    "length_url",
    "length_hostname",
    "nb_hyperlinks",
    "web_traffic",
    "longest_words_raw",
    "longest_word_path",
    "avg_word_path",
    "char_repeat",
]

# The one genuine multi-valued category hiding in this dataset: the URL's top-level
# domain (.com, .ru, .edu, ...). The dataset's own 87 columns only flag *suspicious*
# TLDs (`suspecious_tld`) as a 0/1 flag; they never keep the actual TLD identity, even
# though ".edu"/".gov" vs. ".link"/".app" turns out to be a strong, genuine signal
# (see notebook 02). We extract it ourselves and encode it, the way the fraud-detection
# project encoded `category` / `merchant`.
TLD_COL = "tld"
RARE_TLD_MIN_COUNT = 20  # used only for the one-hot comparison in notebook 02, Step 5


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw CSV exactly as published."""
    return pd.read_csv(path)


def clean_sentinels(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the -1 / -2 / -12 'WHOIS lookup failed' codes into real NaNs and add a
    missing-value indicator for each one (one of the imputation strategies from class:
    keep a flag that says a value was missing, instead of silently guessing it)."""
    out = df.copy()
    for col in SENTINEL_COLS:
        out[col + "_missing"] = (out[col] < 0).astype(int)
        out[col] = out[col].mask(out[col] < 0)
    return out


def extract_tld(url: str) -> str:
    """The public-suffix TLD of a URL ('com', 'co.uk', 'edu', ...), 'none' when the
    hostname has no valid registrable suffix (itself a suspicious sign, see notebook 02).
    """
    return tldextract.extract(url).suffix or "none"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean sentinels, extract the TLD, and add the log-transformed versions of the
    skewed features. Must be called before `make_X_y` / `make_X_y_regression`."""
    out = clean_sentinels(df)
    out[TLD_COL] = out[URL_COL].apply(extract_tld)
    for col in LOG_FEATURES:
        out["log_" + col] = np.log1p(out[col])
    return out


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Count-frequency encoding for one categorical column: replaces each category
    with how often it appeared in the TRAINING fold. Unlike mean-encoding or Weight
    of Evidence, it never looks at the target, so it carries no data-leakage risk
    (the concern that made the fraud-detection project avoid those two for `merchant`).
    A category never seen during training (e.g. a rare TLD) maps to 0."""

    def fit(self, X, y=None):
        s = X.iloc[:, 0] if hasattr(X, "iloc") else pd.Series(np.ravel(X))
        self.counts_ = s.value_counts()
        return self

    def transform(self, X):
        s = X.iloc[:, 0] if hasattr(X, "iloc") else pd.Series(np.ravel(X))
        return s.map(self.counts_).fillna(0).to_numpy().reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["tld_frequency"])


def _base_numeric_features(df: pd.DataFrame) -> list:
    """All numeric columns usable by a model: everything except the url, the target,
    the zero-variance columns, the TLD text column (encoded separately, see
    build_preprocessor), and the raw versions of the log-transformed columns
    (we keep the log_ version instead, so each signal is used once)."""
    drop = set(DROP_FOR_MODELLING) | {TARGET, TLD_COL} | set(LOG_FEATURES)
    return [c for c in df.columns if c not in drop and not c.startswith("log_")]


def classification_feature_lists(df: pd.DataFrame) -> list:
    """Feature list for the phishing/legitimate classifier (notebook 04):
    every engineered numeric feature (incl. the log_ versions and the two WHOIS
    missing-value flags), plus the TLD column -- the one genuine category in this
    dataset, frequency-encoded inside build_preprocessor()."""
    base = _base_numeric_features(df)
    logs = ["log_" + c for c in LOG_FEATURES]
    return base + logs + [TLD_COL]


def make_X_y(df: pd.DataFrame):
    """df must already have gone through add_features(). Returns (X, y) for classification,
    y = 1 for phishing, 0 for legitimate."""
    features = classification_feature_lists(df)
    X = df[features]
    y = (df[TARGET] == PHISHING_LABEL).astype(int)
    return X, y


def build_preprocessor(features: list) -> ColumnTransformer:
    """The preprocessing half of every model Pipeline in notebook 04:
    - domain_age / domain_registration_length: median-impute (fit on the training
      fold only, inside the pipeline, so nothing leaks from validation/test), then scale.
    - tld: the one genuine categorical column. Frequency-encoded (fit on the training
      fold only, see FrequencyEncoder) then scaled, chosen in notebook 02, Step 5 after
      comparing it against one-hot, ordinal, mean-encoding and Weight of Evidence.
    - every other numeric feature: StandardScaler only (no missing values to fill).
    StandardScaler was chosen over Min-Max/Robust in notebook 02, Step 8: once the
    heaviest skew is already tamed by the log1p features (LOG_FEATURES), standardization
    beat the other two scalers for the one scale-sensitive model tested (KNN)."""
    sentinel_features = [c for c in SENTINEL_COLS if c in features]
    tld_features = [c for c in [TLD_COL] if c in features]
    other_features = [
        c for c in features if c not in sentinel_features and c not in tld_features
    ]

    sentinel_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    tld_pipe = Pipeline(
        [
            ("freq", FrequencyEncoder()),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("sentinel", sentinel_pipe, sentinel_features),
            ("tld", tld_pipe, tld_features),
            ("scale", StandardScaler(), other_features),
        ]
    )


# ---------------------------------------------------------------------------
# Regression task (notebook 03): predict a site's Google PageRank (0-10) from its
# URL/page/traffic features, for cases where a live PageRank lookup is unavailable
# or rate-limited. Tried first against `domain_age` (R^2 0.70) and two other
# candidates -- log(web_traffic) (R^2 0.54) and domain_registration_length
# (R^2 0.43) -- page_rank came out clearly the most predictable (R^2 0.89), so it
# replaced domain_age as the regression target. `domain_age` is still used
# throughout the project as a classification feature (notebook 04) and is in fact
# this regression's single strongest predictor.
# ---------------------------------------------------------------------------
REG_TARGET = "page_rank"


def make_X_y_regression(df: pd.DataFrame):
    """df must already have gone through add_features(). Every row has a known
    page_rank (no WHOIS-style missing values here), so unlike domain_age no rows
    need to be dropped -- we just exclude the target itself."""
    drop = {REG_TARGET, TARGET, URL_COL}
    features = [c for c in classification_feature_lists(df) if c not in drop]
    X = df[features]
    y = df[REG_TARGET]
    return X, y, features
