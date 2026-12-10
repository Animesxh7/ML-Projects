# Project 07 — NeighborWise
## K-Nearest Neighbors (KNN) Classification

A compact Streamlit concept demo. Change `k`, choose two input features, inspect decision regions and a normalized confusion matrix, and try a sample prediction.

### Dataset
UCI Dry Bean: 13,611 observations, 16 numerical features, 7 bean varieties. [Dataset page](https://archive.ics.uci.edu/dataset/602/dry+bean) · DOI `10.24432/C50S4B` · CC BY 4.0.

### Concepts demonstrated
- KNN is a supervised, instance-based, distance-based classifier.
- `k` controls the number of neighbors voting on a prediction.
- Scaling matters because distance is used.
- Decision regions visualize the model in a two-feature space.
- Accuracy, weighted F1 and a confusion matrix evaluate classification.

The app uses a stratified 75/25 train-test split. `StandardScaler` is inside a pipeline, so it is fitted on training data only.

### Run locally
```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
python download_data.py
streamlit run app.py
```
If the CSV is absent, the app can fetch the dataset automatically when internet is available.

### Files
- `app.py` — Streamlit application
- `download_data.py` — fetches and saves the CSV
- `notebooks/NeighborWise_KNN.ipynb` — model walkthrough
- `requirements.txt` — dependencies

### Experiment
Compare `k = 1, 5, 15, 25`. Observe how the decision regions and weighted F1 change.
