import math
import sys
from pathlib import Path

import joblib
import pandas as pd
from django.conf import settings
from django.shortcuts import render

sys.path.insert(0, str(settings.BASE_DIR))

from src.live_features import extract_live_row  # noqa: E402
from src.preprocess import add_features  # noqa: E402

from .allowlist import is_allowlisted
from .forms import URLForm

_CACHE = {}


def _display_value(value):
    if isinstance(value, float) and math.isnan(value):
        return "missing (WHOIS/RDAP failed)"
    return round(value, 3) if isinstance(value, float) else value


def _get_model_and_top_features(n_top=8):
    """Load the no-reputation model once per process and cache it, along with the
    names of its globally most important features (static per model, computed once
    rather than on every request)."""
    if "bundle" not in _CACHE:
        bundle = joblib.load(Path(settings.BASE_DIR) / "models" / "phishing_model_no_reputation.joblib")
        importances = bundle["model"].named_steps["model"].feature_importances_
        names = bundle["model"].named_steps["prep"].get_feature_names_out()
        names = [n.split("__", 1)[1] for n in names]
        ranked = [name for name, _ in sorted(zip(names, importances), key=lambda t: -t[1])]
        _CACHE["bundle"] = bundle
        _CACHE["top_features"] = ranked[:n_top]
    return _CACHE["bundle"], _CACHE["top_features"]


def check_url(request):
    result = None
    if request.method == "POST":
        form = URLForm(request.POST)
        if form.is_valid():
            url = form.cleaned_data["url"]
            bundle, top_features = _get_model_and_top_features()
            model, features = bundle["model"], bundle["features"]

            row = extract_live_row(url)
            df = add_features(pd.DataFrame([row]))
            X = df[features]
            proba = float(model.predict_proba(X)[0, 1])
            pred = bool(model.predict(X)[0])
            allowlisted = is_allowlisted(row["_content_registered_domain"])

            result = {
                "url": url,
                # The ML verdict/probability are always the real model output, never
                # hidden or replaced -- allowlisting only changes which one is shown
                # as "the" verdict, and the template always shows both.
                "verdict": "phishing" if pred else "legitimate",
                "probability": round(proba * 100, 1),
                "allowlisted": allowlisted,
                "allowlisted_domain": row["_content_registered_domain"],
                "ptr_verified": "_ptr_verified_domain" in row,
                "page_fetched": row["_page_fetched"],
                "whois_found": row["_whois_found"],
                "top_features": [(name, _display_value(df[name].iloc[0])) for name in top_features],
            }
    else:
        form = URLForm()
    return render(request, "detector/index.html", {"form": form, "result": result})
