"""
Train and save a no-reputation Random Forest Regressor for page_rank, mirroring
train_no_reputation_model.py's reasoning for the classifier: the saved
models/page_rank_model.joblib uses google_index and log_web_traffic as inputs,
both unavailable live (Google's PageRank API and the Alexa traffic-rank API are
both long discontinued) -- so it can't honestly run on live-extracted features.

Checked before wiring this into the Django app, not assumed: removing those two
features costs real but modest accuracy (R^2 0.89 -> 0.85, RMSE 0.86 -> 0.99),
the same kind of trade the no-reputation classifier already makes.

Run once: python3 -m src.train_no_reputation_regressor
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import (
    MODELS_DIR,
    RANDOM_STATE,
    add_features,
    build_preprocessor,
    load_raw,
    make_X_y_regression,
)

REPUTATION_FEATURES = ["google_index", "log_web_traffic"]


def main():
    df = add_features(load_raw())
    X, y, features = make_X_y_regression(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    reduced_features = [c for c in features if c not in REPUTATION_FEATURES]
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(reduced_features)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE
                ),
            ),
        ]
    )
    pipe.fit(X_train[reduced_features], y_train)

    test_r2 = pipe.score(X_test[reduced_features], y_test)
    print(f"Test R2: {test_r2:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out = MODELS_DIR / "page_rank_model_no_reputation.joblib"
    joblib.dump(
        {
            "model": pipe,
            "name": "Random Forest Regressor (no reputation)",
            "features": reduced_features,
        },
        out,
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
