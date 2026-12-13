# E-Commerce Purchase Intent Prediction

A session-level machine learning project that explores online shopping behaviour and estimates whether a browsing session will end in a purchase. It uses the **UCI Online Shoppers Purchasing Intention Dataset** and combines data-quality checks, exploratory analysis, feature engineering, model evaluation, error analysis, and a Streamlit demo.

> **Scope:** The dataset contains aggregated session records. This repository does not currently ingest live clickstream events or implement a streaming architecture. The Streamlit app scores a manually entered session summary; it is a prototype, not a production real-time recommendation system.

## Problem

Online retailers want to understand which browsing sessions are more likely to convert. This project treats purchase intention as a binary classification problem:

- `Revenue = True`: the session resulted in a purchase.
- `Revenue = False`: the session did not result in a purchase.

The output is a probability estimate that can support analysis and prioritization. It should not be treated as a guaranteed purchase or as evidence that a coupon or other intervention will cause a conversion.

## Dataset

- **Source:** [UCI Machine Learning Repository – Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
- **Raw observations:** 12,330 sessions
- **Columns:** 17 predictors and the `Revenue` target
- **Preparation in the notebook:** 125 exact duplicate rows removed, leaving 12,205 sessions
- **Missing values:** none in the supplied raw dataset

The predictors describe page counts and durations, bounce and exit rates, page values, month, visitor type, weekend status, and technical/traffic categories.

## Workflow

1. **Data understanding and quality audit** – inspect schema, missing values, duplicates, class imbalance, and nominal integer-coded categories.
2. **Exploratory analysis** – examine session behaviour and conversion patterns.
3. **Feature engineering** – derive total pages, total duration, average time per page, product-page share, and exit-minus-bounce.
4. **Preprocessing** – impute numeric/categorical fields, scale numeric features, and one-hot encode categorical fields within a scikit-learn pipeline.
5. **Model comparison and tuning** – compare baseline and tree-based classifiers, then tune a HistGradientBoosting pipeline with stratified cross-validation.
6. **Evaluation** – report ROC-AUC, PR-AUC, precision, recall, F1, threshold behaviour, and error patterns on a held-out test set.
7. **Leakage sensitivity** – compare performance with and without `PageValues`, which may contain information closely associated with conversion progress.
8. **Business-policy exploration** – simulate intervention scenarios using explicitly assumed commercial inputs. These are hypotheses, not measured campaign outcomes.

## Reported notebook results

The notebook's saved outputs report the following on its untouched, stratified test split:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.9365 |
| PR-AUC (average precision) | 0.7571 |
| F1 at tuned threshold | 0.6939 |
| Purchase precision | 0.66 |
| Purchase recall | 0.73 |
| Tuned threshold | 0.3345 |

These figures describe the notebook's fitted pipeline and recorded split. They are not a guarantee of future performance. The random split and shuffled stratified cross-validation estimate performance on randomly sampled sessions, not on a later time period or a different retailer.

### Important interpretation notes

- `PageValues` is a potential domain-leakage concern because it can reflect value associated with pages visited before a transaction. The notebook therefore includes an ablation without this field. The recorded no-`PageValues` cross-validation ROC-AUC is **0.7748**.
- The campaign simulation uses assumed average order value, margin, coupon cost, and uplift. Its recorded targeted-policy net lift is **-$295.44**, while the blanket-coupon scenario is **+$1,112.26** under those assumptions. This result does **not** support claiming that the targeted policy is profitable. The assumptions and calculations need sensitivity analysis and real A/B-test evidence before any business recommendation.
- The model predicts association, not causation. A higher score does not show that a discount, chat prompt, or recommendation will change a customer's behaviour.

## Repository files

| File | Purpose |
|---|---|
| `online_shoppers_intention.ipynb` | Full analysis, model training, evaluation, and artifact export |
| `online_shoppers_intention.py` | Streamlit session-scoring demo |
| `model_utils.py` | Shared feature engineering and preprocessing pipeline |
| `online_shoppers_intention.csv` | Dataset used by the notebook and demo |
| `requirements.txt` | Python dependencies |

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run online_shoppers_intention.py
```

The app loads `artifacts/purchase_intent_pipeline.joblib` and `artifacts/model_metadata.json` when they exist. If they are absent, it trains a demo HistGradientBoosting pipeline on the bundled, deduplicated dataset and uses a 0.50 threshold. In that fallback mode, the app clearly labels the model and warns that the notebook's held-out metrics do not apply to it.

To reproduce the notebook's reported evaluation and export its tuned pipeline, run `online_shoppers_intention.ipynb` from the repository root. The notebook writes the model and metadata under `artifacts/`.

## Current limitations and next steps

- The source data is a static, aggregated session dataset, not a live event stream.
- No temporal holdout is available in the current notebook workflow; future-period generalization remains untested.
- Probability calibration and uncertainty/reliability analysis are not yet included.
- Intervention economics are assumption-driven and require sensitivity analysis plus randomized experiments.
- The app is a demonstration interface, not a deployed production service.

## References

Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications, 31*, 6893–6908.
