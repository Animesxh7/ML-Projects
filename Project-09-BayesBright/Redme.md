Project 09 — BayesBridge
A traditional machine-learning classification project demonstrating Naive Bayes on the UCI Mushroom dataset. Includes a complete notebook and an interactive Streamlit application.

Safety: Educational benchmark only. Never use this model, its predictions, or this dataset to decide whether a real mushroom is safe to eat. UCI notes that mushrooms of unknown edibility were combined with the poisonous class and that there is no simple rule for determining edibility.

Dataset
Source: UCI Machine Learning Repository — Mushroom
Rows: 8,124; features: 22 categorical attributes; target: class (e = edible label, p = poisonous / not-recommended label).
Missing data: 2,480 missing values in stalk-root, represented by ? in the raw data.
Class distribution: 4,208 edible-label and 3,916 poisonous/not-recommended-label records.
Folder structure
Project-09-BayesBridge/
├── app.py
├── download_data.py
├── requirements.txt
├── README.md
├── data/
│   └── mushrooms.csv  (downloaded separately)
└── notebooks/
    └── BayesBridge_Complete.ipynb
Setup
Python 3.10 or newer recommended.

cd Project-09-BayesBridge
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
streamlit run app.py
The CSV is downloaded from UCI and saved in data/mushrooms.csv; internet is required for the initial download.

App sections
Explore data: overview, class balance, missing-value profile, categorical distributions.
Probability lab: inspect category frequencies.
Model performance: accuracy, precision, recall, F1, confusion matrix, classification report and 5-fold CV.
Feature insights: compare category proportions by dataset class.
Predict: enter categorical attributes and inspect model probabilities.
Naive Bayes concepts: Bayes theorem, priors, likelihoods, independence, variants and smoothing.
Modeling
Stratified train/test split.
CategoricalNB: most-frequent imputation + ordinal encoding.
MultinomialNB and BernoulliNB: most-frequent imputation + one-hot encoding.
Preprocessing is fitted inside scikit-learn Pipelines to avoid test leakage.
Alpha is exposed as a smoothing control.
Viva questions
State Bayes' theorem.
What are prior probability and likelihood?
Explain conditional independence.
Compare CategoricalNB, MultinomialNB and BernoulliNB.
Why encode categorical values?
What is Laplace smoothing?
What happens when alpha is increased?
Why is preprocessing inside a Pipeline important?
Why use stratified splitting?
What is macro F1?
How does Naive Bayes estimate class probabilities?
Why must this dataset never be used for real-world mushroom safety decisions?
Citation
Mushroom [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5959T
