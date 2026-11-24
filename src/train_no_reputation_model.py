"""
Train and save the no-reputation Random Forest (notebook 04, Section 11) as its own
model artifact, so the live Django demo doesn't need google_index/page_rank/web_traffic
-- the three features the ablation showed the model barely needs, and which can't be
queried live anyway (Google's PageRank API and the Alexa traffic-rank API are both
long discontinued).

Run once: python3 -m src.train_no_reputation_model
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import (
    MODELS_DIR,
    RANDOM_STATE,
    add_features,
    build_preprocessor,
    load_raw,
    make_X_y,
)

REPUTATION_FEATURES = ["google_index", "page_rank", "log_web_traffic"]


def main():
    df = add_features(load_raw())
    X, y = make_X_y(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    reduced_features = [c for c in X_train.columns if c not in REPUTATION_FEATURES]
    pipe = Pipeline(
        [
            ("prep", build_preprocessor(reduced_features)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE
                ),
            ),
        ]
    )
    pipe.fit(X_train[reduced_features], y_train)

    test_acc = pipe.score(X_test[reduced_features], y_test)
    print(f"Test accuracy: {test_acc:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out = MODELS_DIR / "phishing_model_no_reputation.joblib"
    joblib.dump(
        {
            "model": pipe,
            "name": "Random Forest (no reputation)",
            "features": reduced_features,
        },
        out,
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
