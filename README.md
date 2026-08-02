# VC Exit Advisor

A working tool for VC firms/investors: enter a startup's investment profile
and get (1) a real machine-learning-predicted likelihood of a "high outcome"
exit (Acquisition, IPO, or Acqui-hire) and (2) a rule-based exit-strategy
recommendation with reasoning, informed by qualitative case-study research.

Built on top of two prior research projects:
- A quantitative VC-exit-prediction study (Random Forest / SHAP methodology)
- A qualitative exit-strategy case-study project (3one4/Toddle, Souled Store, Urban Company)

## What's real here (and what isn't)

- **The prediction is real.** `train_model.py` trains an actual scikit-learn
  `RandomForestClassifier` on 1,070 real startups (data sourced from Tracxn),
  saved to `model/vc_exit_model.joblib`, and served live via FastAPI at
  `/api/predict`. There is no hardcoded lookup table.
- **The playbook layer is intentionally rule-based, not ML**, and is labeled
  as such in the UI. It's a qualitative reasoning layer sitting on top of the
  quantitative prediction — the same way a PM would pair a model's output
  with domain judgment before making a recommendation.
- **Leakage was found and removed twice** during development — see
  "Data & Modeling Notes" below. Both are worth mentioning if asked about
  this project in an interview; catching them is the actual signal of rigor
  here, not the final AUC number.

## Project structure

```
vc-exit-advisor/
├── data/
│   └── VC_Updated_Sectors.csv      # source dataset (1,070 rows, Tracxn export)
├── model/
│   ├── vc_exit_model.joblib        # trained sklearn Pipeline (preprocessing + RandomForest)
│   ├── model_metadata.json         # feature lists, category options, performance metrics
│   ├── feature_importance.csv
│   └── model_performance.csv
├── static/
│   └── index.html                  # single-page frontend (vanilla HTML/CSS/JS)
├── train_model.py                  # training script - rerun anytime to retrain
├── app.py                          # FastAPI backend (serves API + frontend)
├── requirements.txt
└── README.md
```

## Run it locally

```bash
cd vc-exit-advisor
pip install -r requirements.txt

# (optional) retrain from scratch - already done, model/ is pre-built
python train_model.py

# start the app
uvicorn app:app --reload --port 8000
```

Then open **http://localhost:8000** in a browser. That's it — one process
serves both the API and the frontend.

## Deploy it (so you have a live link, not just localhost)

**Render.com (free tier, ~10 min):**
1. Push this folder to a GitHub repo.
2. On Render: New → Web Service → connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Deploy. You'll get a public URL like `vc-exit-advisor.onrender.com`.

**Railway.app** works the same way and is equally fast to set up.

## Data & Modeling Notes (read this before demoing/discussing)

**Target definition:** `high_outcome` = 1 if a company's recorded stage is
`Acquired`, `Public`, or `Acqui-Hired`; 0 otherwise.

**Leakage found and excluded — twice:**
1. `company_stage` (raw), `acquisition_price_usd`, `acquisition_date`,
   `ipo_date` are all *post-outcome* fields — they only exist because the
   outcome already happened. Trivially predictive, so excluded outright.
2. `stage_ord` looked like a legitimate "how far did the company progress"
   feature (used this way in the reference quantitative report), but a
   crosstab showed it near-perfectly separates the classes: every row with
   `stage_ord != 3` has `high_outcome = 0`, because a company still raising
   at, say, Series D simply hasn't exited *yet* in this snapshot — not
   because it's a worse company. Including it would have let the model
   learn the label's own definition rather than real signal, so it's
   excluded too.

**Final feature set:** `founded_year`, `log(total funding)`,
`company_age_at_last_funding`, `country`, `sector_clean`, `investor_type`.

**Five models were trained and compared** (Logistic Regression, kNN, Decision
Tree, Random Forest, MLP), matching the methodology of the reference
quantitative report. 5-fold CV AUC:

| Model | CV AUC | CV AUC (after tuning) |
|---|---|---|
| Random Forest | 0.755 | **0.766** (max_depth 6→10, min_samples_leaf 10→5 — the version shipped) |
| kNN | 0.746 | — |
| Logistic | 0.742 | — |
| Decision Tree | 0.735 | — |
| MLP | 0.708 | — |

Other tuning attempts that did *not* help and were discarded: more trees
(n_estimators=800, no change), Gradient Boosting (slightly worse, 0.751).
That a small, honest hyperparameter search moved the needle by only ~1 point
is itself informative — it confirms the ceiling here is dataset size and
feature richness, not a missed tuning knob.

Before the second leakage fix, AUC was ≈0.99 — a strong signal the earlier
number was fake. 0.755-0.766 is a *harder, real* result for a small,
6-feature dataset, and Random Forest's win here is genuine, not assumed.

**Known limitation:** `founded_year` is the single largest driver (~44%
importance) and biases toward older cohorts, because companies founded more
recently in this snapshot simply haven't had time to exit yet — not
necessarily because they're weaker investments. This is disclosed in the
app's footer. Worth stating plainly if asked, the same way the reference
report disclosed its own imputation and data-scope limitations.

## Ideas for extending this (future work)

- Add founder/team features (education, prior exits) — flagged as a gap in
  both source projects.
- Add macroeconomic context (interest rates, sector funding climate by year).
- Replace the rule-based playbook layer with a second small classifier
  trained on exit-type labels, once enough labeled examples exist per type.
- Add a "compare two profiles" view.

## Stress-testing against real, known outcomes

Before trusting the model's numbers, it was stress-tested two ways:

**1. Against 5 well-documented real Indian startups with known outcomes**
(Zomato and Nykaa — IPO'd; Flipkart — acquired by Walmart; BYJU'S and
PharmEasy — still private, in financial distress). Predictions clustered
tightly in a 40-59% band across all five, regardless of known outcome —
the model did not confidently separate the IPO/acquisition cases from the
distressed ones.

**2. Against 5 held-out rows drawn directly from the training data itself**
(same distribution the model learned from), split evenly between known
exits and known non-exits. Even here, individual predictions were noisy:
an actual real exit ("Stream") scored only 34.7%; an actual non-exit
("Hector Beverages") scored 50.2%.

**What this means, honestly:** a cross-validated AUC of 0.755 is a real,
statistically meaningful signal in aggregate — averaged across hundreds of
companies, the model is genuinely better than chance at separating high-ROI
outcomes from low-ROI ones. But AUC is an *aggregate* measure. It does not
guarantee that any single company's predicted probability is reliable in
isolation, especially for:
- Companies at the extreme edge of the training distribution (megaround,
  billion-dollar-plus unicorns like Flipkart or BYJU'S)
- A dataset this size (1,070 rows, 6 features) fundamentally has a ceiling
  on how precisely it can resolve individual cases, no matter the model

**The right way to use this tool, given that:** as a directional, portfolio-
level signal (useful when scoring many companies and comparing them
relative to each other), not as a confident, standalone verdict on any one
company. That distinction is disclosed in the app itself and should be
stated plainly if this project comes up in an interview — understanding a
model's real limits is the actual skill being demonstrated here, not the
AUC number.
