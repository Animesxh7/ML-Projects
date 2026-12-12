# Project 09 — BayesBridge

A traditional machine-learning classification project demonstrating Naive Bayes on the UCI Mushroom dataset. Includes a complete notebook and an interactive Streamlit application.

> **Safety:** Educational benchmark only. Never use this model, its predictions, or this dataset to decide whether a real mushroom is safe to eat. UCI notes that mushrooms of unknown edibility were combined with the poisonous class and that there is no simple rule for determining edibility.

## Dataset
- **Source:** [UCI Machine Learning Repository — Mushroom](https://archive.ics.uci.edu/dataset/73/mushroom)
- **Rows:** 8,124; **features:** 22 categorical attributes; **target:** `class` (`e` = edible label, `p` = poisonous / not-recommended label).
- **Missing data:** 2,480 missing values in `stalk-root`, represented by `?` in the raw data.
- **Class distribution:** 4,208 edible-label and 3,916 poisonous/not-recommended-label records.

## Folder structure
```text
Project-09-BayesBridge/
├── app.py
├── download_data.py
├── requirements.txt
├── README.md
├── data/
│   └── mushrooms.csv  (downloaded separately)
└── notebooks/
    └── BayesBridge_Complete.ipynb
```

## Setup
Python 3.10 or newer recommended.
```bash
cd Project-09-BayesBridge
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
streamlit run app.py
```
The CSV is downloaded from UCI and saved in `data/mushrooms.csv`; internet is required for the initial download.

## App sections
1. Explore data: overview, class balance, missing-value profile, categorical distributions.
2. Probability lab: inspect category frequencies.
3. Model performance: accuracy, precision, recall, F1, confusion matrix, classification report and 5-fold CV.
4. Feature insights: compare category proportions by dataset class.
5. Predict: enter categorical attributes and inspect model probabilities.
6. Naive Bayes concepts: Bayes theorem, priors, likelihoods, independence, variants and smoothing.

## Modeling
- Stratified train/test split.
- `CategoricalNB`: most-frequent imputation + ordinal encoding.
- `MultinomialNB` and `BernoulliNB`: most-frequent imputation + one-hot encoding.
- Preprocessing is fitted inside scikit-learn Pipelines to avoid test leakage.
- Alpha is exposed as a smoothing control.

## Viva questions
1. State Bayes' theorem.
2. What are prior probability and likelihood?
3. Explain conditional independence.
4. Compare CategoricalNB, MultinomialNB and BernoulliNB.
5. Why encode categorical values?
6. What is Laplace smoothing?
7. What happens when alpha is increased?
8. Why is preprocessing inside a Pipeline important?
9. Why use stratified splitting?
10. What is macro F1?
11. How does Naive Bayes estimate class probabilities?
12. Why must this dataset never be used for real-world mushroom safety decisions?

## Citation
Mushroom [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5959T
