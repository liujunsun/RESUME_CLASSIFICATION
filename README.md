# Résumé Industry Classifier

Classifies a résumé into one of 7 GICS industry sectors (e.g. Financials, Health Care, IT) from its raw text, with a small Streamlit app to try it.

**Test accuracy: 84%** · weighted F1 0.84 on a held-out 20% split (497 résumés).

## Problem
Recruiters and job boards sort thousands of résumés by industry by hand. This model does a first pass automatically from the text alone.

## What it does
- Extracts text from ~2,500 PDF résumés across 24 job categories
- Maps job categories to 7 GICS sectors (e.g. Accountant, Banking → Financials)
- Cleans text (stopwords, lemmatisation) and trains a TF-IDF → SMOTE → LightGBM pipeline
- Streamlit app: paste a résumé, get the predicted sector

## How it works
```
PDF résumés ──PyMuPDF──▶ text ──clean──▶ TF-IDF ──SMOTE──▶ LightGBM ──▶ GICS sector
```
- **Baselines compared:** several classic models; LightGBM was strongest (79% val accuracy before tuning)
- **Tuning:** Optuna search on LightGBM (CV F1 0.80), then refit on train+val
- **Class imbalance:** SMOTE oversampling inside the pipeline (Consumer Staples has only 13 test samples)

| Sector | Precision | Recall | F1 |
|---|---|---|---|
| Financials | 0.85 | 0.89 | 0.87 |
| Industrials | 0.86 | 0.87 | 0.87 |
| Communication Services | 0.89 | 0.76 | 0.82 |
| Consumer Discretionary | 0.78 | 0.85 | 0.82 |
| Information Technology | 0.75 | 0.88 | 0.81 |
| Consumer Staples | 0.90 | 0.69 | 0.78 |
| Health Care | 0.77 | 0.74 | 0.76 |

## Run locally
```
cd Deploy
pip install -r requirements.txt
streamlit run app.py
```
The app needs at least 500 words of résumé text.

To retrain, open `resume_classification.ipynb` (needs PyMuPDF, nltk, optuna, seaborn in addition to the app requirements).

## Data
`data/` holds the public [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) (PDFs grouped by job category).

## What I learned
- Mapping fine-grained labels to broader classes (24 roles → 7 sectors) can make a noisy problem learnable
- SMOTE belongs *inside* the pipeline so synthetic samples never leak into validation
- Tune coarse first, then refine the search space around the best trial
