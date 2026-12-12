from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.naive_bayes import CategoricalNB, MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

st.set_page_config(page_title="BayesBridge", page_icon="◈", layout="wide")
BG="#0B0F16"; PANEL="#121A26"; BORDER="#263244"; MUTED="#94A3B8"; ACCENT="#F05B68"
st.markdown(f'''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html,body,[class*="css"]{{font-family:'DM Sans',sans-serif}} .stApp{{background:{BG};color:#E8EEF7}}
.block-container{{padding-top:2rem;max-width:1500px}} h1,h2,h3{{font-family:'Space Grotesk',sans-serif}}
.hero{{padding:26px 30px;border:1px solid {BORDER};border-radius:18px;background:linear-gradient(120deg,#151F2D,#101722 65%,#241923);margin-bottom:22px}}
.eyebrow{{color:{ACCENT};font-size:12px;font-weight:700;letter-spacing:.16em;text-transform:uppercase}}
.hero h1{{font-size:38px;margin:8px 0 5px;color:#F8FAFC}} .hero p{{color:#A9B6C8;margin:0}}
.kpi{{background:#111A27;border:1px solid {BORDER};padding:16px 18px;border-radius:13px}} .kpi-label{{color:{MUTED};font-size:13px}}
.kpi-value{{color:#F8FAFC;font-family:'Space Grotesk';font-size:27px;font-weight:700;margin-top:4px}}
.section{{font-family:'Space Grotesk';font-size:20px;font-weight:600;margin:12px 0 14px}}
div[data-testid="stMetric"]{{background:{PANEL};border:1px solid {BORDER};border-radius:13px;padding:13px 16px}}
div[data-testid="stMetricLabel"],div[data-testid="stMetricLabel"] p{{color:{MUTED}!important}}
div[data-testid="stMetricValue"],div[data-testid="stMetricValue"] div,div[data-testid="stMetricValue"] p{{color:#F8FAFC!important;-webkit-text-fill-color:#F8FAFC!important}}
.stTabs [data-baseweb="tab-list"]{{gap:8px;border-bottom:1px solid {BORDER}}}.stTabs [data-baseweb="tab"]{{color:#A9B6C8;padding:12px 15px}}
.stTabs [aria-selected="true"]{{color:{ACCENT}!important;border-bottom-color:{ACCENT}!important}}
</style>''',unsafe_allow_html=True)

FEATURES=['cap-shape','cap-surface','cap-color','bruises','odor','gill-attachment','gill-spacing','gill-size','gill-color','stalk-shape','stalk-root','stalk-surface-above-ring','stalk-surface-below-ring','stalk-color-above-ring','stalk-color-below-ring','veil-type','veil-color','ring-number','ring-type','spore-print-color','population','habitat']
DATA=Path(__file__).parent/'data'/'mushrooms.csv'
@st.cache_data
def load_data():
    d=pd.read_csv(DATA,dtype=str).replace('?',np.nan); d.columns=[c.strip().lower() for c in d.columns]; return d

def make_model(kind, alpha, categories):
    if kind=='CategoricalNB':
        return Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1)),('model',CategoricalNB(alpha=alpha))])
    clf=MultinomialNB(alpha=alpha) if kind=='MultinomialNB' else BernoulliNB(alpha=alpha)
    return Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OneHotEncoder(handle_unknown='ignore')),('model',clf)])

st.markdown('''<div class="hero"><div class="eyebrow">Machine learning · probabilistic classification lab</div><h1>BayesBridge <span style="color:#F05B68">/</span> Think in probabilities.</h1><p>Explore conditional independence, compare Naive Bayes variants and classify categorical mushroom profiles.</p></div>''',unsafe_allow_html=True)
if not DATA.exists():
    st.error('Dataset not found. Download the official UCI dataset first.'); st.code('python download_data.py\nstreamlit run app.py'); st.markdown('[UCI Mushroom dataset](https://archive.ics.uci.edu/dataset/73/mushroom)'); st.stop()
df=load_data(); missing_cols=[c for c in FEATURES+['class'] if c not in df.columns]
if missing_cols: st.error(f'Expected columns not found: {missing_cols}'); st.stop()
df=df[FEATURES+['class']].dropna(subset=['class']); df['class']=df['class'].str.lower(); df=df[df['class'].isin(['e','p'])]
with st.sidebar:
    st.markdown('## ◈ Experiment controls'); kind=st.selectbox('Naive Bayes variant',['CategoricalNB','MultinomialNB','BernoulliNB'])
    alpha=st.select_slider('Smoothing · alpha',[0.01,0.05,0.1,0.5,1.0,2.0,5.0],value=1.0)
    test_pct=st.slider('Test set (%)',15,35,20,5); seed=st.number_input('Random seed',1,9999,42)
    st.divider(); st.success('Imputation and encoding are fitted inside the model pipeline.')
X=df[FEATURES]; y=df['class']; Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_pct/100,random_state=int(seed),stratify=y)
categories=[sorted(X[c].dropna().astype(str).unique().tolist()) for c in FEATURES]
model=make_model(kind,float(alpha),categories); model.fit(Xtr,ytr); pred=model.predict(Xte); classes=list(model.named_steps['model'].classes_)
tabs=st.tabs(['Explore data','Probability lab','Model performance','Feature insights','Predict','Naive Bayes concepts'])
with tabs[0]:
    st.markdown('<div class="section">Dataset overview</div>',unsafe_allow_html=True)
    cols=st.columns(4)
    for col,label,val in zip(cols,['Mushroom records','Categorical features','Target classes','Missing feature values'],[f'{len(df):,}','22','2',f'{df[FEATURES].isna().sum().sum():,}']): col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{val}</div></div>',unsafe_allow_html=True)
    l,r=st.columns(2)
    with l:
        cnt=df['class'].value_counts().rename(index={'e':'Edible label','p':'Poisonous / not-recommended label'}).rename_axis('Class').reset_index(name='Samples')
        st.plotly_chart(px.pie(cnt,names='Class',values='Samples',hole=.6,color_discrete_sequence=['#4E9DCE','#F05B68']),use_container_width=True)
    with r:
        miss=df[FEATURES].isna().sum().sort_values(ascending=False).reset_index(); miss.columns=['Feature','Missing']
        st.plotly_chart(px.bar(miss[miss.Missing>0],x='Missing',y='Feature',orientation='h',color_discrete_sequence=['#F05B68']),use_container_width=True)
    f=st.selectbox('Feature to inspect',FEATURES,index=4); counts=df.groupby([f,'class'],dropna=False).size().reset_index(name='Samples')
    counts['class']=counts['class'].map({'e':'Edible label','p':'Poisonous / not-recommended label'})
    st.plotly_chart(px.bar(counts,x=f,y='Samples',color='class',barmode='group',color_discrete_sequence=['#4E9DCE','#F05B68']),use_container_width=True)
    with st.expander('Preview dataset'): st.dataframe(df.head(25),use_container_width=True)
with tabs[1]:
    f=st.selectbox('Choose a categorical feature',FEATURES,index=4,key='prob_feature'); counts=df[f].fillna('Missing').value_counts().rename_axis('Category').reset_index(name='Records')
    st.plotly_chart(px.bar(counts,x='Category',y='Records',color='Category'),use_container_width=True)
    st.caption('Naive Bayes combines class priors with feature likelihoods. The chart shows overall category frequency.')
with tabs[2]:
    acc=accuracy_score(yte,pred); prec=precision_score(yte,pred,pos_label='p',zero_division=0); rec=recall_score(yte,pred,pos_label='p',zero_division=0); f1=f1_score(yte,pred,pos_label='p',zero_division=0)
    cols=st.columns(4)
    for c,n,v in zip(cols,['Accuracy','Poisonous-label precision','Poisonous-label recall','Poisonous-label F1'],[acc,prec,rec,f1]): c.metric(n,f'{v:.3f}')
    l,r=st.columns(2)
    with l:
        cm=confusion_matrix(yte,pred,labels=['e','p']); fig=px.imshow(cm,text_auto=True,x=['Edible label','Poisonous label'],y=['Edible label','Poisonous label'],color_continuous_scale='Blues'); st.plotly_chart(fig,use_container_width=True)
    with r: st.dataframe(pd.DataFrame(classification_report(yte,pred,labels=['e','p'],target_names=['Edible label','Poisonous label'],output_dict=True)).T.round(3),use_container_width=True)
    cv=cross_val_score(make_model(kind,float(alpha),categories),X,y,cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=int(seed)),scoring='f1_macro'); st.metric('5-fold CV · macro F1',f'{cv.mean():.3f} ± {cv.std():.3f}')
with tabs[3]:
    f=st.selectbox('Feature to compare by class',FEATURES,index=4,key='insight_feature'); sub=df[[f,'class']].copy(); sub[f]=sub[f].fillna('Missing')
    prop=pd.crosstab(sub[f],sub['class'],normalize='index').reset_index(); prop.columns=[f,'Edible label','Poisonous / not-recommended label']
    long=prop.melt(id_vars=f,var_name='Class',value_name='Within-category share')
    st.plotly_chart(px.bar(long,x=f,y='Within-category share',color='Class',barmode='stack',color_discrete_sequence=['#4E9DCE','#F05B68']),use_container_width=True)
with tabs[4]:
    st.markdown('<div class="section">Build a categorical sample</div>',unsafe_allow_html=True); st.caption('Select recorded feature categories. This is a dataset demonstration, not a food-safety tool.')
    values={}; cols=st.columns(2)
    for i,f in enumerate(FEATURES):
        opts=sorted(df[f].dropna().astype(str).unique()); values[f]=cols[i%2].selectbox(f.replace('-',' ').title(),opts,key='input_'+f)
    sample=pd.DataFrame([values],columns=FEATURES)
    if st.button('Run Naive Bayes prediction',type='primary',use_container_width=True):
        result=model.predict(sample)[0]; probs=model.predict_proba(sample)[0]; pmap=dict(zip(classes,probs))
        st.markdown(f'<div class="kpi"><div class="kpi-label">MODEL OUTPUT · DATASET LABEL</div><div class="kpi-value">{"Edible label" if result=="e" else "Poisonous / not-recommended label"}</div></div>',unsafe_allow_html=True)
        pdata=pd.DataFrame({'Class':['Edible label','Poisonous / not-recommended label'],'Probability':[pmap.get('e',0),pmap.get('p',0)]})
        st.plotly_chart(px.bar(pdata,x='Class',y='Probability',range_y=[0,1],color='Class',color_discrete_sequence=['#4E9DCE','#F05B68']),use_container_width=True)
        st.error('SAFETY WARNING: Never eat or handle a wild mushroom based on this model or dataset. Unknown-edibility examples are grouped with the poisonous class; this is an educational benchmark only.')
with tabs[5]:
    concepts={'Bayes theorem':'P(class | features) is proportional to P(features | class) × P(class).','Conditional independence':'Naive Bayes assumes features are conditionally independent given the class.','Class prior':'P(class) is the baseline frequency of each class in training data.','Likelihood':'P(feature value | class) measures how often a category occurs within a class.','CategoricalNB':'Designed for discrete categorical feature values encoded as non-negative category indices.','MultinomialNB':'Works with non-negative count-like or indicator features; one-hot inputs are a useful demonstration.','BernoulliNB':'Models binary feature presence or absence, often represented by binary indicators.','Laplace smoothing':'Alpha prevents zero likelihood estimates for categories unseen in a class.'}
    for title,body in concepts.items():
        with st.expander(title): st.write(body)
    st.warning('This historical mushroom benchmark must not be used to make real-world edibility decisions.')
