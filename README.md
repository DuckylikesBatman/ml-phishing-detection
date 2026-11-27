# Phishing URL Detection — CSC365 Programming Workshop II

A machine learning project built with the same methodology taught in the course (data
exploration → visualization → preprocessing → regression → classification), applied to the
**"Web page phishing detection"** dataset (Hannousse & Yahiouche, Mendeley Data, 2021):
11,430 URLs, 87 pre-extracted features, balanced 50/50 between `legitimate` and `phishing`, plus
one more feature engineered from the raw URL ourselves (the TLD, see below).

## How this maps to the syllabus milestones

| Week | Milestone | Notebook |
|---|---|---|
| 4 | Find a dataset, identify an ML application | `dataset_phishing.csv` — binary classification + a regression target (`page_rank`) |
| 6 | Apply preprocessing; visualize key patterns | [`01_eda_and_visualization.ipynb`](notebooks/01_eda_and_visualization.ipynb), [`02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) |
| 8 | Machine learning — Regression | [`03_regression_pagerank.ipynb`](notebooks/03_regression_pagerank.ipynb) |
| 10–11 | Machine learning — Classification, compare models after cross-validation | [`04_classification_phishing.ipynb`](notebooks/04_classification_phishing.ipynb) |
| 13 | Django interface | [`webapp/`](webapp/) + [`detector/`](detector/) — paste a URL, get a live prediction |

## Project layout

```
data/raw/dataset_phishing.csv     the original dataset
src/preprocess.py                 shared cleaning / feature / pipeline code, imported by every notebook
src/live_features.py              live feature extraction for the Django app (see below)
src/train_no_reputation_model.py  saves notebook 04 Section 11's ablation model as its own artifact
src/train_no_reputation_regressor.py  same idea for the regression task (notebook 03) -- see "Django app" below
notebooks/
  01_eda_and_visualization.ipynb  data quality, class balance, correlations, seaborn charts
  02_preprocessing.ipynb          sentinel cleanup, zero-variance drop, log features, scaler comparison, split
  03_regression_pagerank.ipynb    predict Google PageRank (0-10) from URL/page/traffic structure
  04_classification_phishing.ipynb  phishing vs. legitimate classifier, 5-fold CV, test evaluation
results/                          every chart (results/eda/) and comparison table the notebooks produce
models/                           saved model bundles (joblib): phishing_model.joblib, page_rank_model.joblib,
                                   phishing_model_no_reputation.joblib, page_rank_model_no_reputation.joblib
                                   (the two "no_reputation" bundles are what the Django app actually uses)
webapp/, detector/, manage.py     the Django app (week-13 milestone) -- see "Django app" below
```

Run the notebooks in order (01 → 02 → 03 → 04); each one only needs `data/raw/dataset_phishing.csv`
and `src/preprocess.py` — 02/03/04 don't depend on saved output from a previous notebook, they just
repeat the same cleaning steps via `src/preprocess.py` for consistency.

## Key decisions and findings

- **No row reduction needed.** Unlike a raw transactions log, this dataset is already a manageable
  11,430 rows — the "reduce to fit on a laptop" step from the earlier fraud-detection project doesn't apply here.
- **One real categorical column, extracted ourselves: the TLD.** The dataset's own 87 columns are
  already numeric, but none of them keep the URL's actual top-level domain (`.com`, `.ru`, `.edu`, ...)
  — only a 0/1 "unusual TLD" flag. We extracted it (343 unique values) and compared one-hot, ordinal,
  count-frequency, mean-encoding and Weight-of-Evidence by 5-fold CV (notebook 02, Step 5). Every
  encoding beat dropping the column; **count frequency** tied the best score (with WoE) without WoE's
  target-leakage risk or one-hot's 45+ extra columns, so it's the one used in the final pipeline
  (`FrequencyEncoder` in `src/preprocess.py`).
- **Two WHOIS columns use negative sentinel codes for "missing"** (`domain_age`, `domain_registration_length`,
  about 16% and 0.4% of rows). Cleaned with the missing-indicator method from class: sentinel → `NaN` +
  a `*_missing` flag, then median-imputed inside the model pipeline (fit on training folds only).
- **Six zero-variance columns** (`nb_or`, `ratio_nullHyperlinks`, `ratio_intRedirection`, `ratio_intErrors`,
  `submit_email`, `sfh`) are dropped — every row has the same value, so they carry no information.
- **Scaler comparison on our own data picked `StandardScaler`**, not `RobustScaler` — a different
  answer than the earlier fraud project, because the heaviest skew here is already tamed by a `log1p`
  transform on 8 count/length features before scaling is even compared (notebook 02, Step 9).
- **The dataset is perfectly balanced (50/50)**, so plain accuracy is meaningful here, unlike a real-world
  fraud stream — no class weighting or custom alert threshold is needed.

## Results

**Classification (notebook 04)** — 5-fold cross-validation, then one held-out test set (2,286 URLs):

| Model | CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.967** | **0.962** | 0.958 | 0.968 | **0.963** | **0.994** |
| Logistic Regression | 0.951 | 0.939 | 0.936 | 0.942 | 0.939 | 0.984 |
| KNN (k=5) | 0.940 | 0.948 | 0.965 | 0.931 | 0.948 | 0.979 |
| Decision Tree | 0.938 | 0.944 | 0.946 | 0.941 | 0.944 | 0.939 |

Random Forest wins on every metric and catches 1,106 of 1,143 phishing URLs in the test set with only
49 false alarms. The top features (`google_index`, `page_rank`, `nb_hyperlinks`, `web_traffic`, `nb_www`,
`domain_age`) match the correlations found in notebook 01 almost exactly — the model learned the same
signals a human analyst would look for. Adding `tld` moved the needle only slightly in the full model
(CV F1 0.9666 → 0.9669) since the strongest signals (`google_index`, `page_rank`) already dominate, but
it's a clear, independently-useful signal on its own (see notebook 02, Step 5).

**Robustness check (notebook 04, Section 11).** `google_index`, `page_rank` and `web_traffic` all need
an *established* web history before they mean anything — a phishing URL minutes after registration
won't have any of that, which is exactly the case a real detector most needs to catch. Retraining the
same Random Forest with those three columns removed (keeping `domain_age`, which WHOIS returns
instantly even for a brand-new domain) costs far less than expected: test accuracy only drops from
96.2% to 95.6% (F1 0.963 → 0.956, ROC-AUC 0.994 → 0.989). With the reputation columns gone, the model
leans on `log_nb_hyperlinks`, `domain_age`, `nb_www`, `ratio_extHyperlinks` and `phish_hints` — genuine
page-content and URL-structure signals. So the model isn't mostly a "how old and popular is this site"
shortcut; it holds up close to its original strength on signals available the moment a URL is seen.

**Feature selection (notebook 04, Section 12).** The full model uses all 84 engineered features, but
the importance ranking is heavily concentrated: the top 20 account for ~80% of the model's total
decision weight, and 27 of the 84 contribute almost nothing (importance under 0.001). Retraining on
just those top 20 columns costs only 0.5 points of test accuracy (96.2% → 95.8%) and 0.5 points of F1
(96.3% → 95.8%). For a URL-scoring service, computing 20 features instead of 84 is a meaningfully
simpler, faster pipeline for almost the same accuracy.

**Regression (notebook 03)** — predicting a site's **Google PageRank (0–10)** from its URL/page/traffic
structure, for when a live PageRank lookup isn't available. We tested four candidate targets first
(notebook 03, Section 1) rather than assuming: `page_rank` (R² 0.89) was clearly more predictable than
`domain_age` (R² 0.72, our first attempt), `log(web_traffic)` (R² 0.54) or `domain_registration_length`
(R² 0.43) — `page_rank` is itself computed by Google from signals like site age and traffic that this
dataset already captures, which is exactly why it's so learnable from the rest of the columns.

| Model | CV R² | CV RMSE (points) | CV MAE (points) |
|---|---|---|---|
| **Random Forest Regressor** | **0.885** | **0.860** | **0.568** |
| Linear Regression | 0.681 | 1.432 | 1.117 |

Test R² 0.89, median absolute error ≈ 0.32 points on the 0–10 scale, and 80.3% of predictions land
within 1 point of the real value — driven mostly by `domain_age` and `log_web_traffic`. Notably,
`domain_age` is the top feature for predicting `page_rank`, while `page_rank` was the top feature in our
first attempt at predicting `domain_age` — the two columns share most of the same underlying "how
established is this site" signal, which is also why both are such strong phishing clues in notebook 04.

## Django app (week 13)

```
pip install -r requirements.txt
python3 manage.py migrate      # one-time: sets up the default admin/sessions sqlite db
python3 manage.py runserver
```
Then open `http://127.0.0.1:8000/`, paste a URL, and submit.

**How it works.** You paste a raw URL — not pre-computed feature values. `src/live_features.py`
fetches the page and reconstructs, live, the ~81 raw columns the model needs: URL/hostname/path
lexical counts, word-length stats, HTML structure (hyperlink ratios, forms, favicon, iframes, ...),
a DNS lookup, and an RDAP lookup (falling back to WHOIS where RDAP has no server for the TLD yet) for
`domain_age` / `domain_registration_length`. The result is scored
by **the notebook 04, Section 11 model** — Random Forest *without* `google_index`, `page_rank`, or
`web_traffic` — trained once by `src/train_no_reputation_model.py` and saved to
`models/phishing_model_no_reputation.joblib` (that ablation was only ever fit inline in the notebook
before; this is the first time it's a standalone artifact). That choice isn't just the "no reputation"
robustness story from Section 11 — it's also the only option *available* live: Google's PageRank API
and the Alexa web-traffic-rank API the original dataset used are both long discontinued, so a live
version of the full model couldn't get real values for those three columns even if it wanted them.

**The regression task (notebook 03) is also shown, not just the classification.** The page additionally
displays an estimated Google PageRank (0–10) for the same URL, from a separate Random Forest Regressor.
The originally-saved `models/page_rank_model.joblib` used `google_index` and `log_web_traffic` as inputs
— unavailable live for the same reason as above — so it couldn't honestly run on live-extracted features
either. Checked before wiring it in, not assumed: retraining without those two columns costs real but
modest accuracy (test R² 0.89 → 0.85, RMSE 0.86 → 0.99 points on the 0–10 scale), trained once by
`src/train_no_reputation_regressor.py` and saved to `models/page_rank_model_no_reputation.joblib`. It's
a secondary, clearly-labeled estimate on the result page — it doesn't affect the phishing/legitimate
verdict above it.

**RDAP, not just WHOIS, for domain age.** WHOIS is a legacy text protocol ICANN has been phasing out
since GDPR pushed registrars to redact or reformat it — `python-whois` sometimes gets back `None` or a
malformed date because of this. RDAP is its structured, JSON-based successor; IANA publishes a free,
public bootstrap file (`data.iana.org/rdap/dns.json`) mapping every TLD to its official RDAP server, so
`src/live_features.py` fetches that once per process, looks up the live domain's RDAP server, and reads
clean `registration`/`expiration` event dates directly from JSON — no API key, no signup, no text parsing.
Confirmed against `python-whois` for `google.com`: identical creation date (1997-09-15) and age. Not every
TLD has an RDAP server yet (`.io` is a current gap), so `_whois_lookup` is still tried as a fallback —
verified working end-to-end for both paths (e.g. `github.io` correctly falls through to WHOIS).

**Known limitations, stated plainly:**
- The feature extractor is a best-effort reimplementation from the dataset's column names and
  observed value ranges, not the original paper's own crawler. A few columns are documented
  approximations in `src/live_features.py` (`statistical_report` always 0 — no live PhishTank/StopBadware
  lookup; `ratio_extErrors` always 0 — would need to HEAD-check every external link; `ratio_extRedirection`
  approximated from the redirect chain rather than a true domain-by-domain breakdown).
- If the page can't be fetched (offline, blocked, timed out) or WHOIS fails, the result page says so
  and the prediction falls back to whatever signals *are* available (URL structure, and DNS/WHOIS when
  they succeed) — the same missing-value handling (`*_missing` flags, median imputation) the training
  pipeline already uses for WHOIS failures in the real dataset.
- Pasting a bare domain (`google.com`, no `www.`, no scheme) versus its canonical form
  (`https://www.google.com`) used to score noticeably differently, since the dataset's own URLs are
  mostly already canonical. Fixed: if the only redirect is a same-domain normalization (apex → www,
  http → https), lexical features are computed from the final landing URL instead of the literal input.
  A redirect to a genuinely *different* domain still keeps the original URL's lexical features (that's
  the deceptive thing being evaluated) but judges all HTML-content checks and WHOIS/DNS against the
  domain that actually served the content — otherwise a shortener link hiding a freshly-registered
  phishing domain would get WHOIS'd on the shortener instead of the real destination.
- **No JavaScript execution.** The fetch is a plain HTTP GET, parsed as static HTML — the same thing
  the original dataset's own crawler almost certainly did (running a headless browser for 11,430 URLs
  is far more expensive than a GET). Most sites' content is still in the server-rendered HTML, but a
  heavily client-rendered page (e.g. `google.com`'s homepage, which ships ~14 raw `<a>` tags and one
  large inline script, with the rest of its UI built by JS at runtime) looks structurally sparse —
  low `nb_hyperlinks`, `links_in_tags`, `safe_anchor` — the same shape a minimal phishing page has.
  Checked directly against the model's own training-set legitimate distribution: `google.com` lands
  around the 75th–80th percentile of "suspicious-looking" legitimate examples (18–20% vs. a ~5% median
  for true legitimates in the test set) — elevated, but still a correct "legitimate" call, and every
  one of its feature values sits inside the range real legitimate examples actually take. This is a
  real property of the live extractor, not a scale bug (two of those *were* found and fixed: see the
  git history for `ratio_intHyperlinks`/`ratio_extHyperlinks` and `domain_registration_length`).
- The app makes a server-side HTTP request to whatever URL is pasted in, so `src/live_features.py`
  guards against SSRF: it refuses hostnames that resolve to private/loopback/link-local addresses, and
  redirects are followed one hop at a time (not via `requests`' own `allow_redirects=True`) so each hop
  is checked *before* it's requested — a public URL that 302s to an internal address is never fetched at
  all, not just discarded after the fact. It also caps how much of the response body it reads (2 MB).
- **Malformed input never reaches the model as a raw crash.** Two real inputs used to produce an
  uncaught exception (and a raw Django 500) instead of a prediction: a non-numeric port
  (`example.com:abc`) and an unterminated IPv6 literal (`http://[::1`). The first is now treated as a
  suspicious-but-scoreable signal; the second — unparseable by `urlsplit` at all, so nothing downstream
  is computable — raises a dedicated `InvalidURLError` that the view turns into a plain "couldn't parse
  this URL" message, consistent with the page's claim that bad input is handled, not rejected with an error page.
- **A non-2xx response (429 rate-limited, 403 blocked, 404, ...) is treated the same as a failed fetch.**
  Many sites — especially app routes like `/dashboard` rather than a marketing homepage — sit behind
  bot-detection (Vercel, Cloudflare, ...) that returns a short interstitial page instead of real content.
  Scoring that interstitial as if it were the site (it often has just one link, pointing at the security
  vendor's own domain, which reads as 100% external hyperlinks) is actively misleading, so its body is
  discarded and the "couldn't fetch the page itself" caveat is shown instead — the same honest fallback
  already used for timeouts/offline sites, rather than a silent, confusing score swing based on a page
  the detector never actually saw.
- This is a class-project demo, not a production security tool — don't point it at anything you
  wouldn't otherwise visit, and don't treat its verdict as authoritative.

**Why `google.com` scores ~18–20%, not near 0% — and why that's shown as-is, not patched.** After the two
scale-bug fixes above, `google.com` still scored ~18–20%. Before accepting that, four things were actually
tested against the real test set (not just this one URL):
- **Probability calibration** (`CalibratedClassifierCV`): a real, global miscalibration does exist, but
  the specific "sparse content" bucket `google.com` falls into is *already* well-calibrated conditionally
  — calibrating wouldn't move its score.
- **Model choice**: Logistic Regression alone scores `google.com` at 0.2% vs. Random Forest's 20.7% — but
  across all 175 real "old domain + sparse content" true-legitimate test examples, LR's mean (20.5%) is
  statistically the same as RF's (22.5%). LR just got lucky here: for a real university lecturer page in
  that same group, LR scores it 96.6% (phishing!) vs. RF's already-imperfect 49.3%. Not a generalizable fix.
- **A soft-voting RF+LR ensemble**: lands `google.com` at 10.4%, but costs 1.2 points of overall accuracy
  and leaves the false-alarm rate on that 175-example group completely unchanged (15/175 either way) —
  the improvement for this one URL is coincidence, not a systematic gain.
- **An "old domain ⇒ trustworthy" rule**: directly contradicted by the dataset — **22.7% of domains 20+
  years old in the training data are labeled phishing** (attackers commonly abuse hijacked or abandoned
  old domains precisely because age looks trustworthy). This rule would be factually wrong, not just weak.

No combination of retraining, recalibration, or model choice reproduces "obviously legitimate" the way a
human recognizes `google.com` — the 81-feature set and the dataset's own label distribution don't contain
that information. A short, explicit allowlist (bypassing the ML score for a handful of well-known domains)
was built and tested at one point and genuinely worked — but it was then deliberately removed: this project
exists to show the model's real behavior, and a rule-based exception, however clearly labeled, is still a
patch over that behavior rather than an honest result. What's shown now, for every URL including `google.com`,
is always the model's unmodified output. The finding above is kept here specifically *because* it's more
valuable than a clean number would be: it demonstrates that the elevated score is a real, data-grounded
property of this feature set and training distribution (see the no-JS-execution limitation above), not
something a different model, a recalibration, or a plausible-sounding rule can responsibly fix away.

**The same question for raw IPs, resolved the same way.** `ip` (hostname is a raw IP, not a domain) is a
genuinely strong signal in the training data — 88.2% of raw-IP URLs there are phishing, vs. 43.2% for
domain-name URLs, since attackers use bare IPs for free/anonymous hosting. An IP-based allowlist (extended
with reverse-DNS verification — confirming an IP's PTR record resolves to, and forward-confirms back from,
an already-trusted organization like Google or GitHub, the same technique mail servers use to validate a
sending IP) was also built, tested end-to-end, and also removed for the same reason. It's worth recording
what it got right, since a future version of this project (or a real production system) might reasonably
want it back: it correctly refused to trust a phishing site's rented-VPS hosting-provider PTR
(`ec2-...-amazonaws.com`) while correctly recognizing `140.82.112.3`, a GitHub edge IP never hardcoded
anywhere, purely from its *verified* reverse DNS. That distinction — verifying which organization actually
operates an address, rather than trusting any address with *some* PTR record — is the part worth keeping
in mind if this gets revisited.

Tests: `python3 manage.py test detector` (7 view-layer tests, mocked except one real end-to-end
malformed-URL check, no network calls) and `python3 -m unittest src.test_live_features` (22 unit tests
for the pure feature-extraction logic — word stats, char-repeat, domain matching, the SSRF guard
including the redirect-chasing fix, and the malformed-URL handling — the exact functions where this
project's real bugs lived).
