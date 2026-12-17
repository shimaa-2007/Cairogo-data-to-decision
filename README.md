# CairoGo: Risk to Operational Decisions

CairoGo turns ride-hailing request data into estimated failure probabilities and batch-level operational recommendations. It combines data-quality repairs, predictive modeling, customer and text analyses, and a constrained decision policy. A FastAPI service exposes prediction and decision endpoints, while a dashboard presents risk, recommendations, budget and capacity use, and analysis results.

<img width="2720" height="1530" alt="Gemini_Generated_Image_b757tcb757tcb757" src="https://github.com/user-attachments/assets/46c63fc8-1801-49f3-9368-03b4ca26919c" />



## Tech Stack

* **Core & Data Processing:** Python, NumPy, pandas
* **Machine Learning & Statistics:** scikit-learn (`HistGradientBoostingClassifier`, `LogisticRegression`, `KNeighborsClassifier`, `MLPClassifier`, `KMeans`, `MultinomialNB`, `LinearSVC`, `IsotonicRegression`), Joblib
* **Serving & Containerization:** FastAPI, Uvicorn, Docker
* **Visualization & Analysis:** Streamlit, Jupyter Lab

## Project Overview

The project:

* Predicts the probability that a ride request will fail (`p_fail`) from information available when the request is made.
* Audits and repairs source-data issues, compares failure models on time-ordered splits, segments customers, evaluates a simplified adaptation of Local-k against fixed-k, and compares text-review classifiers.
* Converts request-level risk into operational actions subject to eligibility, batch-capacity, and budget constraints.
* Provides a FastAPI service for `/health`, `/predict`, and `/decide`, plus a Streamlit dashboard for communicating results.

The predictor uses the same feature preparation for training and scoring. It is designed to handle missing values and previously unseen categories without relying on hidden labels or looking up request IDs.

## Repository Structure

| Path | Purpose | 
| ----- | ----- | 
| `predict.py` | Loads the saved model, data fixes, and reference tables; scores requests and writes `trip_id,p_fail`. | 
| `policy.py` | Assigns actions for a batch using predictions, published rules, and customer history. | 
| `DECISION_RULES.json` | Published action costs, effectiveness assumptions, eligibility, loss assumptions, capacity, and budget. | 
| `customer_history.csv` | Customer completed-trip counts used by the policy's estimated-loss calculation. | 
| `segments.csv` | Customer-to-cluster assignments. | 
| `holdout_predictions.csv` | Saved request-level holdout probabilities (`trip_id,p_fail`). | 
| `decisions.csv` | Saved action and estimated-benefit results, one row per request. | 
| `results.json` | Structured audit, validation, segmentation, review, and decision-analysis results. | 
| `team_analysis.ipynb` | Reproducible analysis notebook documenting Parts 1–2. | 
| `model.joblib`, `fixes.json`, `tables/` | Saved model bundle, data repairs, and reference tables read by `predict.py`. | 
| `data_audit.py`, `data_fixes.py`, `feature_builder.py`, `failure_model.py`, `train.py`, `validation.py` | Audit, repair, feature preparation, model, training, and validation modules. | 
| `analysis/` | Supporting customer-segmentation and review-disagreement analysis scripts. | 
| `CairoGo_pack_v03/` | Included data pack files (`trips.csv`, `recent_labelled.csv`, `holdout_inputs.csv`, and reference tables). | 
| `reviews/` | Labelled and unlabelled review data used for text analysis. | 
| `service_starter/` | FastAPI, Docker, requirements, and request-test starter files. | 
| `dashboard_starter/` | Streamlit dashboard starter. | 
| `check_submission.py` | Checks team or individual submission structure and formats; does not assess analysis quality. | 

> **Workspace vs. submission layout:** The current workspace uses `service_starter/` and `dashboard_starter/`. For the packaged team submission layout, place the service files under `service/` and the dashboard files and generated summary under `dashboard/`.

## Data Auditing and Key Findings

Key findings recorded in `results.json`:

* **Join repair:** Before repair, **7.83%** of trip rows had a `pickup_zone` name that did not match a current `zone_name`. Legacy zone names (`6th October`, `Helwan`, `Qalyub`) are mapped through `zones.legacy_name -> zones.zone_name` before joining, reducing unmatched rows to **0%**.
* **Distance unit shift:** Starting on **2026-08-27**, `distance_km` values were recorded in miles rather than kilometres (after/before median ratio $\approx \mathbf{0.621}$, close to $1 / 1.609344$). The inference-time repair converts shifted values back to kilometres by **multiplying by `1.609344`**. This repair is saved in `fixes.json` and applied in the shared feature-building path.
* **Leakage:** Post-request fields (`cancel_reason`, `driver_arrival_min`, `trip_rating`, `actual_trip_time_min`) were removed from model inputs because they are unavailable at decision time and reveal the outcome.
* **Confounding:** The global slope is **-0.2088**, while the within-`pickup_zone_type` slope is **+0.4643** (Simpson's paradox). Zone type is essential context when interpreting the relationship between distance and trip time.
* **Informative missingness (MNAR):** Missing weather and driver-rating values were treated as informative rather than assumed random. Recorded missing shares are **4.09%** for weather and **17.67%** for driver rating, with failure-rate differences of **0.0294** and **0.0553**, respectively.

## Modeling, Segmentation, Local-k, and Text Reviews

### Failure Model

Model comparisons use chronological/time-based validation rather than randomizing future requests into training. In `results.json`, `HistGradientBoostingClassifier` (`hgb`) leads the evaluated alternatives:

* **AUC:** `0.9311`
* **Recall@15:** `0.5762`
* **Brier score:** `0.0768`
* **Cost (threshold 0.2):** `0.2579`

The comparison also includes Logistic Regression, scaled fixed-k nearest neighbours (`k=15`), Local-k, and a neural network (`MLPClassifier`). The recorded neural-network decision is `do_not_deploy`. The deployed inference model is implemented in `failure_model.py`.

### Customer Segmentation

Scaled K-means (`k=3`) was fitted on six customer-profile features: `log_n_requests`, `fail_rate`, `mean_fare`, `mean_distance`, `night_share`, and `cash_share`. The resulting segments are:

* **Short-trip regulars** (Cluster 0)
* **Long high-fare riders** (Cluster 1)
* **Night riders** (Cluster 2)

Recorded metrics: **silhouette `0.2394`**, mean pairwise **ARI `0.9983`** across 5 random seeds. These segments describe customer patterns; they do not imply that segment-based policy changes improve outcomes.

### Local-k vs. Fixed-k

The Local-k experiment chooses a neighbourhood size per training point, stores a smoothed neighbour consensus, and averages the consensus of the three nearest training points for a query. Tuning is performed on training data only, and evaluation uses five forward-in-time folds.

* **Mean cost delta (`Local-k - Fixed-k`):** `+0.0277` (std `0.0104`)
* **Conclusion:** `worse` (cost evaluated at threshold `0.2` as `(4 * FN + FP) / n`).

### Text-Review Comparisons

The review analysis compares TF-IDF features with Multinomial Naive Bayes and a linear SVM (`LinearSVC`), documenting five held-out disagreements and highlighting how specific tokens (such as `fries`, `garlic`, `not`, `romantic`, and `yum`) pull the two classifiers toward different labels.

## Constrained Decision Policy (`policy.py`)

### Actions and Eligibility

Assumptions defined in `DECISION_RULES.json`:

| Action | Cost per request | Assumed effectiveness | Eligibility | 
| ----- | ----- | ----- | ----- | 
| `NO_ACTION` | 0 EGP | 0.00 | Always | 
| `CONTACT_CUSTOMER` | 5 EGP | 0.15 | Always | 
| `REASSIGN_DRIVER` | 15 EGP | 0.35 | Only when `eta_estimate_min` is known and **> 5** | 
| `OFFER_INCENTIVE` | 30 EGP | 0.55 | Always | 

### Estimated Loss and Incremental Benefit

For each request, estimated loss is calculated from the customer's prior completed trips (`0` for unseen customers):

```text
est_loss = 50 + 10 * min(completed_trips, 15)   (EGP)
```

For action `a`, estimated incremental benefit (`EIB`) is:

```text
EIB(a) = p_fail * effectiveness(a) * est_loss - cost(a)
EIB(NO_ACTION) = 0
```

An action is selected only when it is eligible and has strictly positive `EIB`.

### Batch Constraints and Baselines

* **Capacity:** at most `floor(0.15 * batch_size)` non-`NO_ACTION` decisions.
* **Budget:** total action cost may not exceed `3 EGP * batch_size`.
* **Proposed policy (`budget_priced_lagrangian`):** searches a budget shadow price and then deterministically fills or upgrades actions within remaining capacity and budget, breaking ties by ascending `trip_id`.
* **Baselines:** `no_action`, `top_risk_contact`, and `cost_aware`.

On the saved public holdout (`results.json`), estimated incremental benefits are **0 EGP** (`no_action`), **3,673.39 EGP** (`top_risk_contact`), **8,857.32 EGP** (`cost_aware`), and **9,506.23 EGP** (`proposed`).

## How to Run and Reproduce

Run commands from the repository root (examples use `CairoGo_pack_v03`).

### 1. Score requests (`predict.py`)

```powershell
python -m pip install -r requirements.txt
python predict.py --input CairoGo_pack_v03\holdout_inputs.csv --output holdout_predictions.csv
```

### 2. Apply the decision policy (`policy.py`)

```powershell
python policy.py --input CairoGo_pack_v03\holdout_inputs.csv --predictions holdout_predictions.csv --output decisions.csv --summary dashboard\summary.json
```

### 3. Run the analysis notebook

```powershell
jupyter lab team_analysis.ipynb
```

### 4. Validate a packaged team submission

```powershell
python check_submission.py team T_20230603.zip CairoGo_pack_v03
```

*(Checks structure and formats; does not validate analytical claims or model quality.)*

### 5. Run the FastAPI service

```powershell
python -m pip install -r service_starter\requirements.txt
python -m uvicorn service_starter.app:app --host 127.0.0.1 --port 8000
```

In a second terminal, test `/health` and `/predict`:

```powershell
python service_starter\test_request.py http://127.0.0.1:8000 CairoGo_pack_v03\holdout_inputs.csv
```

For the packaged layout (`service/Dockerfile`):

```powershell
docker build -f service/Dockerfile -t cairogo-team .
```

### 6. Run the Streamlit dashboard

```powershell
python -m pip install streamlit==1.60.0
python -m streamlit run dashboard_starter\app.py
```

*(Generate `dashboard\summary.json` using the `policy.py --summary` command above first.)*
