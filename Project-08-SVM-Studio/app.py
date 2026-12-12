from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA

st.set_page_config(page_title="SVM Studio", page_icon="◈", layout="wide", initial_sidebar_state="expanded")

BG = "#0B0F16"
PANEL = "#121A26"
BORDER = "#263244"
MUTED = "#94A3B8"
INK = "#E8EEF7"
ACCENT = "#F05B68"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] {{ font-family:'DM Sans',sans-serif; }}
.stApp {{ background:{BG}; color:{INK}; }}
.block-container {{ padding-top:2rem; padding-bottom:3rem; max-width:1500px; }}
h1,h2,h3 {{ font-family:'Space Grotesk',sans-serif; letter-spacing:-.035em; }}
.hero {{ padding:26px 30px; border:1px solid {BORDER}; border-radius:18px; background:linear-gradient(120deg,#151F2D,#101722 65%,#241923); margin-bottom:22px; }}
.eyebrow {{ color:{ACCENT}; font-size:12px; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }}
.hero h1 {{ font-size:38px; margin:8px 0 5px; color:#F8FAFC; }}
.hero p {{ color:#A9B6C8; margin:0; font-size:15px; }}
.section {{ font-family:'Space Grotesk'; font-size:20px; font-weight:600; margin:12px 0 14px; }}
.panel {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:15px; padding:18px 20px; }}
.small {{ color:{MUTED}; font-size:13px; }}
.kpi {{ background:#111A27; border:1px solid {BORDER}; padding:16px 18px; border-radius:13px; }}
.kpi-label {{ color:{MUTED}; font-size:13px; }}
.kpi-value {{ color:#F8FAFC; font-family:'Space Grotesk'; font-size:27px; font-weight:700; margin-top:4px; }}
div[data-testid="stMetric"] {{ background:#121A26; border:1px solid {BORDER}; border-radius:13px; padding:13px 16px; }}
div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] p {{ color:{MUTED} !important; }}
div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] div, div[data-testid="stMetricValue"] p {{ color:#F8FAFC !important; -webkit-text-fill-color:#F8FAFC !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap:8px; border-bottom:1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ color:#A9B6C8; padding:12px 15px; }}
.stTabs [aria-selected="true"] {{ color:{ACCENT} !important; border-bottom-color:{ACCENT} !important; }}
.stButton>button {{ border-radius:10px; border:1px solid {BORDER}; background:#1A2636; color:#F8FAFC; }}
div[data-testid="stDataFrame"] {{ border:1px solid {BORDER}; border-radius:12px; }}
hr {{ border-color:{BORDER}; }}
</style>
""", unsafe_allow_html=True)

DATA_PATH = Path(__file__).parent / "data" / "banknote_authentication.csv"
FEATURES = ["variance", "skewness", "curtosis", "entropy"]
LABELS = {0: "Genuine", 1: "Forged"}

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip().lower() for c in df.columns]
    return df

df = load_data()
st.markdown("""
<div class="hero">
  <div class="eyebrow">Machine learning · classification lab</div>
  <h1>SVM Studio <span style="color:#F05B68">/</span> Find the boundary.</h1>
  <p>Explore support vectors, compare kernels, tune the margin and classify banknote samples.</p>
</div>
""", unsafe_allow_html=True)

if df is None:
    st.error("Dataset not found. Download it first using the setup instructions below.")
    st.code("python download_data.py\nstreamlit run app.py", language="bash")
    st.markdown("Dataset source: [UCI Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote%2Bauthentication)")
    st.stop()

missing = [c for c in FEATURES + ["class"] if c not in df.columns]
if missing:
    st.error(f"Dataset columns missing: {missing}. Run download_data.py again.")
    st.stop()

df = df[FEATURES + ["class"]].dropna().copy()
df["class"] = df["class"].astype(int)
df["Authenticity"] = df["class"].map(LABELS)

with st.sidebar:
    st.markdown("## ◈ Model controls")
    st.caption("Configure the SVM experiment")
    kernel = st.selectbox("Kernel", ["rbf", "linear", "poly"], index=0, format_func=lambda x: {"rbf":"RBF · nonlinear", "linear":"Linear", "poly":"Polynomial"}[x])
    C = st.select_slider("Regularization · C", options=[0.01,0.1,0.5,1,2,5,10,25,50,100], value=5)
    gamma = st.selectbox("Gamma", ["scale", "auto", 0.001, 0.01, 0.1, 1], index=0)
    degree = st.slider("Polynomial degree", 2, 6, 3, disabled=kernel != "poly")
    test_size = st.slider("Test set (%)", 15, 35, 20, 5)
    seed = st.number_input("Random seed", min_value=1, max_value=9999, value=42)
    st.divider()
    st.caption("Preprocessing")
    st.success("StandardScaler is fitted inside the Pipeline to prevent data leakage.")

X = df[FEATURES]
y = df["class"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=int(seed), stratify=y)
model = Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel=kernel, C=float(C), gamma=gamma, degree=degree, probability=True, class_weight=None, random_state=int(seed)))])
model.fit(X_train, y_train)
pred = model.predict(X_test)
proba = model.predict_proba(X_test)
svc = model.named_steps["svc"]
support_count = len(svc.support_)

tabs = st.tabs(["Explore data", "Kernel lab", "Model performance", "Support vectors", "Predict", "SVM concepts"])

with tabs[0]:
    st.markdown('<div class="section">Dataset overview</div>', unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    for col, label, value in [(a,"Banknote samples",f"{len(df):,}"),(b,"Input features","4"),(c,"Classes","2"),(d,"Missing values",str(int(df[FEATURES+["class"]].isna().sum().sum())))]:
        col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>', unsafe_allow_html=True)
    st.write("")
    left,right = st.columns([1,1])
    with left:
        st.markdown('<div class="section">Class distribution</div>', unsafe_allow_html=True)
        counts = df["Authenticity"].value_counts().rename_axis("Class").reset_index(name="Samples")
        fig = px.pie(counts, names="Class", values="Samples", hole=.62, color="Class", color_discrete_map={"Genuine":"#4E9DCE","Forged":"#F05B68"})
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=10,b=10,l=5,r=5), legend_title="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown('<div class="section">Feature distributions</div>', unsafe_allow_html=True)
        chosen = st.selectbox("Feature to inspect", FEATURES, key="dist_feature")
        fig = px.histogram(df, x=chosen, color="Authenticity", marginal="box", barmode="overlay", opacity=.72, color_discrete_map={"Genuine":"#4E9DCE","Forged":"#F05B68"})
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=10,b=10), legend_title="")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="section">Feature relationship</div>', unsafe_allow_html=True)
    xcol,ycol = st.columns(2)
    fx = xcol.selectbox("X-axis", FEATURES, index=0, key="scatter_x")
    fy = ycol.selectbox("Y-axis", FEATURES, index=1, key="scatter_y")
    fig = px.scatter(df, x=fx, y=fy, color="Authenticity", opacity=.68, color_discrete_map={"Genuine":"#4E9DCE","Forged":"#F05B68"}, hover_data=["class"])
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=10,b=10), legend_title="")
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Preview dataset"):
        st.dataframe(df.head(20), use_container_width=True)

with tabs[1]:
    st.markdown('<div class="section">Kernel comparison</div>', unsafe_allow_html=True)
    st.caption("Each candidate uses the same stratified split and a StandardScaler → SVC pipeline.")
    rows=[]
    for k in ["linear","poly","rbf"]:
        candidate=Pipeline([("scaler",StandardScaler()),("svc",SVC(kernel=k,C=float(C),gamma=gamma,degree=degree))])
        candidate.fit(X_train,y_train)
        p=candidate.predict(X_test)
        rows.append({"Kernel":k.title(),"Accuracy":accuracy_score(y_test,p),"Precision":precision_score(y_test,p,zero_division=0),"Recall":recall_score(y_test,p,zero_division=0),"F1":f1_score(y_test,p,zero_division=0)})
    comp=pd.DataFrame(rows)
    st.dataframe(comp.style.format({c:"{:.3f}" for c in ["Accuracy","Precision","Recall","F1"]}), use_container_width=True, hide_index=True)
    fig=px.bar(comp.melt(id_vars="Kernel",var_name="Metric",value_name="Score"),x="Kernel",y="Score",color="Metric",barmode="group", range_y=[0,1.05], color_discrete_sequence=["#F05B68","#4E9DCE","#69B99A","#D9A85C"])
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(t=15,b=10))
    st.plotly_chart(fig,use_container_width=True)
    st.markdown('<div class="section">2D decision boundary explorer</div>', unsafe_allow_html=True)
    st.caption("For visualization only, the selected two features are used to fit a separate 2D SVM.")
    cx,cy=st.columns(2)
    f1=cx.selectbox("Horizontal feature",FEATURES,index=0,key="boundary_x")
    f2=cy.selectbox("Vertical feature",FEATURES,index=1,key="boundary_y")
    if f1==f2:
        st.info("Choose two different features to view a 2D boundary.")
    else:
        x2=df[[f1,f2]].to_numpy()
        scaler2=StandardScaler()
        x2s=scaler2.fit_transform(x2)
        vis=SVC(kernel=kernel,C=float(C),gamma=gamma,degree=degree)
        vis.fit(x2s,y)
        x_min,x_max=x2s[:,0].min()-.6,x2s[:,0].max()+.6
        y_min,y_max=x2s[:,1].min()-.6,x2s[:,1].max()+.6
        xx,yy=np.meshgrid(np.linspace(x_min,x_max,220),np.linspace(y_min,y_max,220))
        zz=vis.predict(np.c_[xx.ravel(),yy.ravel()]).reshape(xx.shape)
        fig=go.Figure()
        fig.add_trace(go.Contour(x=xx[0],y=yy[:,0],z=zz,showscale=False,opacity=.24,colorscale=[[0,"#4E9DCE"],[1,"#F05B68"]],hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x2s[:,0],y=x2s[:,1],mode="markers",marker=dict(color=y,colorscale=[[0,"#4E9DCE"],[1,"#F05B68"]],size=5,opacity=.72,line=dict(width=0)),name="Samples"))
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",xaxis_title=f1+" (scaled)",yaxis_title=f2+" (scaled)",margin=dict(t=10,b=10))
        st.plotly_chart(fig,use_container_width=True)

with tabs[2]:
    st.markdown('<div class="section">Test-set performance</div>', unsafe_allow_html=True)
    m1,m2,m3,m4=st.columns(4)
    for col,label,val in [(m1,"Accuracy",accuracy_score(y_test,pred)),(m2,"Precision",precision_score(y_test,pred,zero_division=0)),(m3,"Recall",recall_score(y_test,pred,zero_division=0)),(m4,"F1 score",f1_score(y_test,pred,zero_division=0))]:
        col.metric(label,f"{val:.3f}")
    left,right=st.columns([.9,1.1])
    with left:
        cm=confusion_matrix(y_test,pred,labels=[0,1])
        fig=px.imshow(cm,text_auto=True,x=["Genuine","Forged"],y=["Genuine","Forged"],color_continuous_scale="Blues",labels=dict(x="Predicted",y="Actual",color="Count"))
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",margin=dict(t=15,b=10))
        st.plotly_chart(fig,use_container_width=True)
    with right:
        report=pd.DataFrame(classification_report(y_test,pred,labels=[0,1],target_names=["Genuine","Forged"],output_dict=True)).T
        st.dataframe(report.round(3),use_container_width=True)
    cv= cross_val_score(model,X,y,cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=int(seed)),scoring="f1")
    st.markdown('<div class="section">5-fold cross-validation</div>',unsafe_allow_html=True)
    st.metric("Mean F1 ± standard deviation",f"{cv.mean():.3f} ± {cv.std():.3f}")
    st.caption("Cross-validation is run on the full dataset with scaling kept inside the pipeline.")

with tabs[3]:
    st.markdown('<div class="section">What defines the boundary?</div>',unsafe_allow_html=True)
    st.metric("Support vectors in training set",f"{support_count:,}")
    sv_idx=svc.support_
    support_frame=X_train.iloc[sv_idx].copy()
    support_frame["Actual class"]=y_train.iloc[sv_idx].map(LABELS).values
    st.caption("Support vectors are the training observations that anchor the separating boundary.")
    st.dataframe(support_frame.head(30),use_container_width=True)
    st.markdown('<div class="section">Support vector proportion</div>',unsafe_allow_html=True)
    st.progress(min(support_count/len(X_train),1.0),text=f"{support_count} of {len(X_train)} training samples ({support_count/len(X_train):.1%}) are support vectors.")
    st.info("A support vector is a sample whose position influences the learned decision boundary. More support vectors are not automatically better or worse.")

with tabs[4]:
    st.markdown('<div class="section">Try a banknote sample</div>',unsafe_allow_html=True)
    st.caption("Adjust the four extracted image features. These are numerical image descriptors, not raw pixels.")
    defaults=X.median()
    cols=st.columns(2)
    values={}
    for i,feature in enumerate(FEATURES):
        lo=float(X[feature].min()); hi=float(X[feature].max())
        values[feature]=cols[i%2].number_input(feature.title(),min_value=lo-abs(lo)*.1-0.01,max_value=hi+abs(hi)*.1+0.01,value=float(defaults[feature]),format="%.5f",key="pred_"+feature)
    sample=pd.DataFrame([values],columns=FEATURES)
    if st.button("Classify banknote",type="primary",use_container_width=True):
        result=int(model.predict(sample)[0])
        confidence=float(model.predict_proba(sample).max())
        color="#F05B68" if result==1 else "#4E9DCE"
        st.markdown(f'<div class="panel"><div class="small">MODEL OUTPUT</div><h2 style="color:{color};margin:8px 0">{LABELS[result]} banknote</h2><div class="small">Highest class probability: {confidence:.1%}</div></div>',unsafe_allow_html=True)
        p=model.predict_proba(sample)[0]
        fig=px.bar(x=["Genuine","Forged"],y=[p[0],p[1]],range_y=[0,1],labels={"x":"Predicted class","y":"Probability"},color=["Genuine","Forged"],color_discrete_map={"Genuine":"#4E9DCE","Forged":"#F05B68"})
        fig.update_layout(showlegend=False,template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(t=10,b=10))
        st.plotly_chart(fig,use_container_width=True)
        st.warning("Educational demonstration only. This model must not be used as a real-world currency verification system.")

with tabs[5]:
    st.markdown('<div class="section">SVM in a nutshell</div>',unsafe_allow_html=True)
    concepts=[
      ("Hyperplane","The decision boundary that separates classes. In two dimensions it is a line; in higher dimensions it is a hyperplane."),
      ("Margin","The distance between the hyperplane and the closest training observations. A maximum-margin classifier seeks a wide margin."),
      ("Support vectors","The closest training observations that determine the position of the boundary."),
      ("C parameter","Controls the penalty for classification errors. A large C prioritizes fitting training data; a smaller C allows a wider, more regularized margin."),
      ("Kernel trick","Computes similarity in an implicit feature space, allowing nonlinear boundaries without explicitly constructing the transformed features."),
      ("Gamma","For RBF and polynomial kernels, controls the influence range of individual training points. Larger RBF gamma can create more localized, complex boundaries."),
      ("Feature scaling","SVMs are distance- and dot-product-sensitive. Standardization helps prevent large-scale features from dominating.")
    ]
    for title,body in concepts:
        with st.expander(title):
            st.write(body)
    st.markdown("**Important:** the displayed 2D boundary is a teaching visualization trained on only two selected features. The main classifier uses all four features.")
    st.caption("Dataset: UCI Machine Learning Repository · Banknote Authentication · 1,372 instances.")
