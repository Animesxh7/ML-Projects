"""NeighborWise: an interactive K-Nearest Neighbors lab on the UCI Dry Bean dataset."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="NeighborWise", page_icon="🫘", layout="wide")

DATA_PATH = Path(__file__).with_name("Dry_Bean_Dataset.csv")
DATA_URL = "https://archive.ics.uci.edu/dataset/602/dry+bean+dataset"
INK, TEAL, ROSE, AMBER, SLATE, GRID = "#16243A", "#0E7C86", "#CF5C6E", "#E3A63B", "#8793A5", "#E3E8EF"
CLASS_COLORS = ["#0E7C86", "#CF5C6E", "#E3A63B", "#6177B8", "#8A6BBE", "#4D9A75", "#D17A42"]

FEATURE_LABELS = {
    "Area": "Area (pixels)", "Perimeter": "Perimeter", "MajorAxisLength": "Major axis length",
    "MinorAxisLength": "Minor axis length", "AspectRation": "Aspect ratio",
    "Eccentricity": "Eccentricity", "ConvexArea": "Convex area",
    "EquivDiameter": "Equivalent diameter", "Extent": "Extent", "Solidity": "Solidity",
    "roundness": "Roundness", "Compactness": "Compactness",
    "ShapeFactor1": "Shape factor 1", "ShapeFactor2": "Shape factor 2",
    "ShapeFactor3": "Shape factor 3", "ShapeFactor4": "Shape factor 4",
}
MODEL_DEFAULTS = {"s_k": 7, "s_weights": "distance", "s_metric": "minkowski", "s_p": 2, "s_test": 20}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Figtree:wght@400;500;600&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea, .stApp button {{ font-family: 'Figtree', system-ui, sans-serif; }}
[data-testid="stIconMaterial"], [data-testid="stIconMaterial"] * {{ font-family: 'Material Symbols Rounded', 'Material Symbols Outlined' !important; }}
h1, h2, h3 {{ font-family: 'Bricolage Grotesque', 'Figtree', sans-serif; letter-spacing: -0.01em; color: {INK}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }}
.hero h1 {{ font-size: 2.6rem; margin: 0 0 .15rem 0; padding: 0; }}
.hero p {{ font-size: 1.05rem; color: #4A5A70; margin: 0 0 .4rem 0; max-width: 68ch; }}
.status {{ color: #5B6B80; font-size: .9rem; margin-bottom: 1rem; }}
[data-testid="stMetric"] {{ background: #fff !important; border: 1px solid {GRID}; border-radius: 10px; padding: 14px 16px; }}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {{ color: #5B6B80 !important; font-size: .85rem; }}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div,
[data-testid="stMetricValue"] p, [data-testid="stMetricValue"] span {{
    color: {INK} !important;
    -webkit-text-fill-color: {INK} !important;
    opacity: 1 !important;
}}
[data-testid="stMetricDelta"] {{ color: #4A5A70 !important; }}
button[data-baseweb="tab"] {{ font-weight: 600; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {GRID}; }}
.verdict {{ background: #fff; border: 1px solid {GRID}; border-radius: 14px; padding: 22px 24px 18px; }}
.verdict .cap {{ color: #5B6B80; font-size: .9rem; }}
.verdict .num {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 2.8rem; line-height: 1.1; font-weight: 700; color: {INK}; }}
.verdict .lab {{ font-weight: 600; margin: .35rem 0 1rem; color: {TEAL}; }}
.callout {{ background: #fff; border: 1px solid {GRID}; border-left: 4px solid {TEAL}; border-radius: 8px; padding: 12px 16px; margin: .4rem 0 1rem; }}
.callout.warn {{ border-left-color: {AMBER}; }}
</style>
""", unsafe_allow_html=True)

def show(fig, height=340, title=None):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=70 if title else 40, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Figtree, sans-serif", color=INK, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=1, xanchor="right"),
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15)) if title else None,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)

def callout(message, warn=False):
    st.markdown(f'<div class="callout{" warn" if warn else ""}">{message}</div>', unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data(path, mtime):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    target = "Class" if "Class" in df.columns else df.columns[-1]
    for c in df.columns:
        if c != target:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    return df, target

@st.cache_resource(show_spinner=False, max_entries=16)
def train_model(_df, data_key, k, weights, metric, p, test_size):
    target = _df.columns[-1]
    X = _df.drop(columns=target)
    y = _df[target].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scale", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric, p=p, n_jobs=-1)),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    return {
        "model": model, "X_train": X_train, "X_test": X_test, "y_train": y_train,
        "y_test": y_test.to_numpy(), "pred": pred, "proba": proba,
        "classes": model.named_steps["knn"].classes_, "features": X.columns.tolist(),
        "n_train": len(X_train), "n_test": len(X_test),
    }

def reset_settings():
    for key, value in MODEL_DEFAULTS.items():
        st.session_state[key] = value

def get_profile(df, target, class_name=None):
    X = df.drop(columns=target)
    if class_name is not None and class_name in df[target].values:
        return df.loc[df[target] == class_name, X.columns].median()
    return X.median()

def scale_matrix(model, frame):
    return model.named_steps["scale"].transform(frame)

st.markdown("""
<div class="hero">
  <h1>NeighborWise</h1>
  <p>Step inside K-Nearest Neighbors. Explore how distance, feature scaling and the value of K
  shape a bean-variety prediction—then inspect the actual neighbours behind each decision.</p>
</div>
""", unsafe_allow_html=True)

if not DATA_PATH.exists():
    st.error("Dataset file not found. Place `Dry_Bean_Dataset.csv` in the same folder as `app.py`.")
    st.code("df = pd.read_csv(\"Dry_Bean_Dataset.csv\")", language="python")
    st.stop()

mtime = DATA_PATH.stat().st_mtime
df, target = load_data(str(DATA_PATH), mtime)
if target != df.columns[-1]:
    df = df[[c for c in df.columns if c != target] + [target]]
profile = df.drop(columns=target)
for key, value in MODEL_DEFAULTS.items():
    st.session_state.setdefault(key, value)

with st.sidebar:
    st.markdown("### Model settings")
    st.slider("Number of neighbours (K)", 1, 25, step=2, key="s_k",
              help="K controls how many nearby training examples vote. Small K is sensitive; large K smooths the boundary.")
    st.selectbox("Voting strategy", ["uniform", "distance"], key="s_weights",
                 help="Uniform gives every neighbour one vote. Distance gives closer neighbours more influence.")
    st.selectbox("Distance metric", ["minkowski", "euclidean", "manhattan"], key="s_metric")
    st.selectbox("Minkowski power (p)", [1, 2, 3], key="s_p",
                 help="p=1 is Manhattan distance; p=2 is Euclidean distance.")
    st.slider("Test set size (%)", 10, 35, step=5, key="s_test")
    st.button("Reset settings", on_click=reset_settings)
    st.caption("All numeric features are standardized before distance calculations.")

with st.spinner("Training KNN and evaluating the held-out data..."):
    art = train_model(df, mtime, st.session_state["s_k"], st.session_state["s_weights"],
                      st.session_state["s_metric"], st.session_state["s_p"], st.session_state["s_test"] / 100)

accuracy = accuracy_score(art["y_test"], art["pred"])
macro_f1 = f1_score(art["y_test"], art["pred"], average="macro")
weighted_f1 = f1_score(art["y_test"], art["pred"], average="weighted")
st.markdown(
    f'<div class="status">Trained on {art["n_train"]:,} beans and tested on {art["n_test"]:,}. '
    f'K = {st.session_state["s_k"]} · {st.session_state["s_weights"]} voting · {st.session_state["s_metric"]} distance</div>',
    unsafe_allow_html=True
)

tab_explore, tab_distance, tab_perf, tab_neighbours, tab_predict, tab_concepts = st.tabs(
    ["Explore data", "Distance lab", "Model performance", "Neighbour inspector", "Predict", "Key concepts"]
)

with tab_explore:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bean samples", f"{len(df):,}")
    c2.metric("Input features", str(df.shape[1] - 1))
    c3.metric("Bean varieties", str(df[target].nunique()))
    c4.metric("Missing values", f"{int(df.isna().sum().sum()):,}")
    left, right = st.columns(2)
    with left:
        counts = df[target].value_counts().sort_values(ascending=True)
        fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h", marker_color=TEAL,
                               text=counts.values, textposition="outside"))
        fig.update_layout(xaxis_title="Number of samples", yaxis_title="")
        show(fig, 360, "Class distribution")
    with right:
        feature = st.selectbox("Feature to inspect", art["features"], format_func=lambda x: FEATURE_LABELS.get(x, x))
        fig = px.box(df, x=target, y=feature, color=target, points=False,
                     color_discrete_sequence=CLASS_COLORS)
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title=FEATURE_LABELS.get(feature, feature))
        show(fig, 360, f"{FEATURE_LABELS.get(feature, feature)} by bean variety")
    with st.expander("Feature summary"):
        st.dataframe(df.groupby(target)[art["features"]].median().round(3), width="stretch")
    with st.expander("Browse a sample of the raw dataset"):
        st.dataframe(df.sample(min(300, len(df)), random_state=42).reset_index(drop=True), width="stretch", height=320)

with tab_distance:
    st.markdown("#### See distance-based classification in two dimensions")
    st.write("Choose two measurements. This lab trains a separate 2-feature KNN model so you can see its decision regions. "
             "The main model still uses all available measurements.")
    a, b = st.columns(2)
    with a:
        x_feature = st.selectbox("Horizontal axis", art["features"], index=art["features"].index("Area") if "Area" in art["features"] else 0)
    with b:
        y_default = art["features"].index("Compactness") if "Compactness" in art["features"] else 1
        y_feature = st.selectbox("Vertical axis", art["features"], index=y_default)
    if x_feature == y_feature:
        st.warning("Choose two different features to draw a 2D decision map.")
    else:
        X2 = art["X_train"][[x_feature, y_feature]]
        y2 = art["y_train"]
        scaler2 = StandardScaler().fit(X2)
        X2s = scaler2.transform(X2)
        k2 = min(st.session_state["s_k"], len(X2s))
        lab2 = KNeighborsClassifier(n_neighbors=k2, weights=st.session_state["s_weights"],
                                    metric=st.session_state["s_metric"], p=st.session_state["s_p"])
        lab2.fit(X2s, y2)
        qx = np.linspace(X2[x_feature].quantile(.01), X2[x_feature].quantile(.99), 130)
        qy = np.linspace(X2[y_feature].quantile(.01), X2[y_feature].quantile(.99), 130)
        xx, yy = np.meshgrid(qx, qy)
        grid = pd.DataFrame({x_feature: xx.ravel(), y_feature: yy.ravel()})
        zz = lab2.predict(scaler2.transform(grid)).reshape(xx.shape)
        class_names = list(lab2.classes_)
        znum = np.vectorize({name: i for i, name in enumerate(class_names)}.get)(zz)
        fig = go.Figure()
        fig.add_trace(go.Contour(x=qx, y=qy, z=znum, showscale=False, opacity=.23,
                                 contours=dict(coloring="fill", showlines=False),
                                 colorscale=[[i/(len(class_names)-1), CLASS_COLORS[i % len(CLASS_COLORS)]]
                                             for i in range(len(class_names))]))
        sample2 = art["X_test"].sample(min(900, len(art["X_test"])), random_state=7)
        labels2 = art["y_test"][sample2.index.to_numpy() - art["X_test"].index.min()] if False else None
        # Use aligned labels directly for the sampled test rows.
        aligned_y = pd.Series(art["y_test"], index=art["X_test"].index).loc[sample2.index]
        fig.add_trace(go.Scatter(x=sample2[x_feature], y=sample2[y_feature], mode="markers",
                                 marker=dict(size=5, color=[CLASS_COLORS[class_names.index(v)] for v in aligned_y],
                                             line=dict(width=.4, color="#FFFFFF")),
                                 text=aligned_y, hovertemplate="%{text}<br>x=%{x:.2f}<br>y=%{y:.2f}<extra></extra>",
                                 name="Test beans"))
        fig.update_layout(xaxis_title=FEATURE_LABELS.get(x_feature, x_feature),
                          yaxis_title=FEATURE_LABELS.get(y_feature, y_feature))
        show(fig, 500, f"Decision regions with K = {k2}")
        callout("Each coloured region is assigned to the majority class among the nearest K training points. "
                "Overlapping classes create irregular boundaries; changing K changes how smooth those boundaries look.")

with tab_perf:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy:.3f}")
    m2.metric("Macro F1", f"{macro_f1:.3f}")
    m3.metric("Weighted F1", f"{weighted_f1:.3f}")
    m4.metric("K", str(st.session_state["s_k"]))
    cm = confusion_matrix(art["y_test"], art["pred"], labels=art["classes"])
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum != 0)
    p1, p2 = st.columns(2)
    with p1:
        fig = go.Figure(go.Heatmap(z=cm_pct, x=art["classes"], y=art["classes"],
                                   colorscale=[[0, "#FFFFFF"], [1, TEAL]], zmin=0, zmax=1,
                                   text=np.vectorize(lambda x: f"{x:.0%}")(cm_pct),
                                   texttemplate="%{text}", showscale=False))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(xaxis_title="Predicted class", yaxis_title="Actual class")
        show(fig, 440, "Row-normalized confusion matrix")
    with p2:
        report = pd.DataFrame(classification_report(art["y_test"], art["pred"],
                               labels=art["classes"], output_dict=True, zero_division=0)).T
        per_class = report.loc[list(art["classes"]), ["precision", "recall", "f1-score"]]
        fig = go.Figure()
        for metric_name, color in [("precision", TEAL), ("recall", ROSE), ("f1-score", AMBER)]:
            fig.add_trace(go.Bar(name=metric_name.title(), x=per_class.index, y=per_class[metric_name], marker_color=color))
        fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.05]), xaxis_title="Bean variety", yaxis_title="Score")
        show(fig, 440, "Performance by class")
    st.markdown("#### How does K change the result?")
    max_k = st.slider("Largest K to compare", 3, 25, 15, step=2)
    ks = list(range(1, max_k + 1, 2))
    if ks[-1] != max_k and max_k % 2 == 1:
        ks.append(max_k)
    sweep_rows = []
    for kval in ks:
        trial = Pipeline([("scale", StandardScaler()),
                          ("knn", KNeighborsClassifier(n_neighbors=kval, weights=st.session_state["s_weights"],
                                                     metric=st.session_state["s_metric"], p=st.session_state["s_p"], n_jobs=-1))])
        trial.fit(art["X_train"], art["y_train"])
        trial_pred = trial.predict(art["X_test"])
        sweep_rows.append({"K": kval, "Accuracy": accuracy_score(art["y_test"], trial_pred),
                           "Macro F1": f1_score(art["y_test"], trial_pred, average="macro")})
    sweep = pd.DataFrame(sweep_rows)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sweep["K"], y=sweep["Accuracy"], mode="lines+markers", name="Accuracy", line=dict(color=TEAL, width=3)))
    fig.add_trace(go.Scatter(x=sweep["K"], y=sweep["Macro F1"], mode="lines+markers", name="Macro F1", line=dict(color=ROSE, width=3)))
    fig.add_vline(x=st.session_state["s_k"], line_dash="dot", line_color=AMBER, annotation_text="Current K")
    fig.update_layout(xaxis_title="Number of neighbours (K)", yaxis_title="Score", yaxis_range=[0, 1.02])
    show(fig, 350, "Validation behaviour across K")
    with st.expander("Full classification report"):
        st.dataframe(report.round(3), width="stretch")

with tab_neighbours:
    st.markdown("#### Inspect the neighbours behind a real test prediction")
    row_number = st.slider("Test example", 0, len(art["X_test"]) - 1, 0)
    row = art["X_test"].iloc[[row_number]]
    actual = art["y_test"][row_number]
    predicted = art["pred"][row_number]
    distances, indices = art["model"].named_steps["knn"].kneighbors(
        art["model"].named_steps["scale"].transform(row), n_neighbors=st.session_state["s_k"]
    )
    neighbour_rows = art["X_train"].iloc[indices[0]].copy()
    neighbour_rows.insert(0, "Neighbour", np.arange(1, len(neighbour_rows) + 1))
    neighbour_rows.insert(1, "Distance (scaled)", distances[0])
    neighbour_rows["Class"] = art["y_train"].iloc[indices[0]].to_numpy()
    a, b, c = st.columns(3)
    a.metric("Actual class", str(actual))
    b.metric("Predicted class", str(predicted))
    c.metric("Nearest distance", f"{distances[0][0]:.3f}")
    if actual == predicted:
        callout("The model classified this held-out example correctly.")
    else:
        callout("This example was misclassified. Inspect the neighbours to see which classes influenced the vote.", warn=True)
    votes = pd.Series(neighbour_rows["Class"]).value_counts()
    fig = go.Figure(go.Bar(x=votes.index, y=votes.values, marker_color=TEAL,
                           text=votes.values, textposition="outside"))
    fig.update_layout(xaxis_title="Neighbour class", yaxis_title="Number of votes")
    show(fig, 300, "Class votes among nearest neighbours")
    st.dataframe(neighbour_rows.round(3), width="stretch")
    st.caption("Distances are calculated after StandardScaler transforms each feature. Smaller distance means more similar in the scaled feature space.")

with tab_predict:
    st.markdown("#### Create a bean profile and classify it")
    st.caption("Choose a starting profile, then adjust the measurements. The trained full-feature model predicts the variety.")
    classes = sorted(df[target].unique())
    preset = st.selectbox("Start from a typical profile", ["Overall median"] + classes)
    defaults = get_profile(df, target, None if preset == "Overall median" else preset)
    values = {}
    with st.form("bean_prediction_form"):
        st.markdown("**Shape and size measurements**")
        cols = st.columns(4)
        for i, feature in enumerate(art["features"]):
            with cols[i % 4]:
                low = float(df[feature].quantile(.001))
                high = float(df[feature].quantile(.999))
                default = float(defaults[feature])
                step = max((high - low) / 1000, 0.001)
                values[feature] = st.number_input(
                    FEATURE_LABELS.get(feature, feature), min_value=low, max_value=high,
                    value=min(max(default, low), high), step=step, format="%.4f",
                    help=f"Observed range: {low:.3f} to {high:.3f}"
                )
        submitted = st.form_submit_button("Classify bean", type="primary")
    if submitted:
        sample = pd.DataFrame([values], columns=art["features"])
        prediction = art["model"].predict(sample)[0]
        probabilities = art["model"].predict_proba(sample)[0]
        ranking = pd.DataFrame({"Variety": art["classes"], "Vote probability": probabilities}).sort_values("Vote probability", ascending=False)
        top_probability = float(ranking.iloc[0]["Vote probability"])
        st.markdown(f"""
        <div class="verdict">
          <div class="cap">Predicted bean variety</div>
          <div class="num">{prediction}</div>
          <div class="lab">Top neighbour-vote share: {top_probability:.1%}</div>
        </div>""", unsafe_allow_html=True)
        fig = go.Figure(go.Bar(x=ranking["Variety"], y=ranking["Vote probability"], marker_color=TEAL,
                               text=[f"{v:.1%}" for v in ranking["Vote probability"]], textposition="outside"))
        fig.update_layout(yaxis=dict(range=[0, min(1.15, max(.2, top_probability * 1.2))]),
                          xaxis_title="Bean variety", yaxis_title="Neighbour vote probability")
        show(fig, 340, "Neighbour vote distribution")
        st.caption("These are KNN vote proportions, not calibrated probabilities. With distance weighting, closer neighbours contribute more vote weight.")

with tab_concepts:
    st.markdown("#### Key concepts")
    st.latex(r"\\hat{y}(x)=\\operatorname{mode}\\{y_i: x_i\\in N_K(x)\\}")
    concepts = {
        "Instance-based learning": "KNN stores training examples and delays generalization until a new sample needs a prediction.",
        "K (number of neighbours)": "The number of nearby training observations that vote. Small K can overfit; large K can smooth away local structure.",
        "Euclidean distance": "The straight-line distance between two points: the square root of the sum of squared feature differences.",
        "Manhattan distance": "The sum of absolute feature differences. It can behave differently from Euclidean distance in higher dimensions.",
        "Feature scaling": "Distance is sensitive to measurement units. StandardScaler puts numeric features on comparable scales using training-set statistics.",
        "Uniform vs distance voting": "Uniform voting gives every neighbour equal influence. Distance voting gives closer examples more influence.",
        "Decision boundary": "The boundary between regions assigned to different classes. K and the chosen features can change its shape.",
        "Curse of dimensionality": "As feature count grows, distances can become less informative and more data may be needed.",
        "Why no native feature importance?": "KNN has no learned coefficient vector like linear models. Its decisions are based on nearby stored examples.",
    }
    for name, description in concepts.items():
        with st.expander(name):
            st.write(description)
    callout("<b>Important:</b> the two-feature decision map is a teaching view. The main evaluation and prediction model uses all 16 numeric measurements.")

st.caption("NeighborWise · Project 07 of 21 · Traditional Machine Learning")
