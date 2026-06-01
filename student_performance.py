"""
============================================================
  Student Performance Measurement System — Streamlit App
  Run: streamlit run app_student.py
  Requires: streamlit scikit-learn pandas numpy matplotlib
============================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import io, base64

import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ─── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Global CSS ──────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Base ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
  }
  section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
  section[data-testid="stSidebar"] .stSlider > label { color: #94a3b8 !important; }
  section[data-testid="stSidebar"] h1,
  section[data-testid="stSidebar"] h2,
  section[data-testid="stSidebar"] h3 { color: #7dd3fc !important; }

  /* ── Headings ── */
  h1 { color: #ffffff !important; font-weight: 700 !important; }
  h2, h3 { color: #e2e8f0 !important; }
  p, li  { color: #cbd5e1 !important; }

  /* ── Hero banner ── */
  .hero-banner {
    background: linear-gradient(135deg, #1e3a5f 0%, #0d47a1 50%, #1565c0 100%);
    border-radius: 18px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    border: 1px solid rgba(125,211,252,0.25);
    box-shadow: 0 20px 60px rgba(0,0,0,0.5);
    text-align: center;
  }
  .hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.5px;
    margin: 0;
  }
  .hero-sub {
    font-size: 1.05rem;
    color: #93c5fd;
    margin-top: 0.5rem;
  }
  .hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2);
    color: #bfdbfe;
    padding: 0.25rem 0.85rem;
    border-radius: 999px;
    font-size: 0.78rem;
    margin: 0.25rem;
    font-weight: 500;
  }

  /* ── Metric cards ── */
  .metric-grid { display: flex; gap: 1.1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
  .metric-card {
    flex: 1; min-width: 150px;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    backdrop-filter: blur(10px);
    transition: transform .2s, box-shadow .2s;
  }
  .metric-card:hover { transform: translateY(-3px); box-shadow: 0 12px 40px rgba(0,0,0,0.4); }
  .metric-label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; font-weight: 600; }
  .metric-value { font-size: 2rem; font-weight: 800; margin-top: 0.3rem; }
  .metric-delta { font-size: 0.78rem; margin-top: 0.2rem; font-weight: 500; }
  .v-blue  { color: #60a5fa; }
  .v-green { color: #34d399; }
  .v-amber { color: #fbbf24; }
  .v-pink  { color: #f472b6; }

  /* ── Section cards ── */
  .section-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 16px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(8px);
  }
  .section-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #e2e8f0;
    letter-spacing: 0.5px;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }

  /* ── Prediction result ── */
  .pred-result {
    background: linear-gradient(135deg, #065f46, #047857);
    border: 1px solid #10b981;
    border-radius: 18px;
    padding: 2.5rem;
    text-align: center;
    box-shadow: 0 0 40px rgba(16,185,129,0.25);
    margin: 1.5rem 0;
  }
  .pred-score {
    font-size: 4.5rem;
    font-weight: 900;
    color: #ffffff;
    line-height: 1;
  }
  .pred-label { font-size: 1rem; color: #6ee7b7; margin-top: 0.4rem; }
  .pred-grade-band {
    display: inline-block;
    padding: 0.4rem 1.2rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.9rem;
    margin-top: 1rem;
  }

  /* ── Risk banner ── */
  .risk-high {
    background: linear-gradient(135deg, #7f1d1d, #991b1b);
    border: 1px solid #f87171;
    border-radius: 12px; padding: 1rem 1.5rem;
    color: #fca5a5; font-weight: 600;
  }
  .risk-low {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid #34d399;
    border-radius: 12px; padding: 1rem 1.5rem;
    color: #6ee7b7; font-weight: 600;
  }

  /* ── Divider ── */
  hr { border-color: rgba(255,255,255,0.08) !important; }

  /* ── Streamlit overrides ── */
  .stButton > button {
    background: linear-gradient(135deg, #2563eb, #3b82f6);
    color: white; border: none; border-radius: 10px;
    padding: 0.65rem 2rem; font-weight: 600; font-size: 1rem;
    width: 100%; transition: all 0.2s;
    box-shadow: 0 4px 20px rgba(59,130,246,0.4);
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #1d4ed8, #2563eb);
    box-shadow: 0 6px 28px rgba(59,130,246,0.6);
    transform: translateY(-1px);
  }
  .stSelectbox > div > div,
  .stSlider > div { background: transparent !important; }
  div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 12px; padding: 1rem;
  }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ─────────────────────────────────────────────────
SEED = 42

def rmse(yt, yp): return np.sqrt(mean_squared_error(yt, yp))

@st.cache_data(show_spinner=False)
def generate_dataset(n=500):
    rng = np.random.default_rng(SEED)
    d = {
        "study_hours":         rng.normal(4.5, 1.8, n).clip(0.5,10.0).round(1),
        "attendance_pct":      rng.normal(75.0,14.0, n).clip(30.0,100.0).round(1),
        "prev_grade":          rng.normal(65.0,14.0, n).clip(20.0,100.0).round(1),
        "sleep_hours":         rng.normal(6.5, 1.1, n).clip(3.0,10.0).round(1),
        "motivation_score":    rng.integers(1,11,n).astype(float),
        "internet_access":     rng.choice([0,1],n,p=[0.20,0.80]).astype(float),
        "tutoring":            rng.choice([0,1],n,p=[0.55,0.45]).astype(float),
        "extracurricular":     rng.choice([0,1],n,p=[0.40,0.60]).astype(float),
        "parental_edu_enc":    rng.choice([0,1,2,3],n,p=[0.10,0.35,0.35,0.20]).astype(float),
        "family_income_enc":   rng.choice([0,1,2],n,p=[0.25,0.50,0.25]).astype(float),
        "teacher_quality_enc": rng.choice([0,1,2],n,p=[0.15,0.55,0.30]).astype(float),
    }
    df = pd.DataFrame(d)
    noise = rng.normal(0,6.0,n)
    df["final_grade"] = (
        df["study_hours"]*3.2 + df["attendance_pct"]*0.28 +
        df["prev_grade"]*0.25 + df["motivation_score"]*0.8 +
        df["internet_access"]*2.5 + df["tutoring"]*2.0 +
        df["parental_edu_enc"]*1.5 + df["family_income_enc"]*0.8 +
        df["teacher_quality_enc"]*1.0 + noise + 10.0
    ).clip(0,100).round(2)
    return df

FEATURE_COLS = [
    "study_hours","attendance_pct","prev_grade","sleep_hours",
    "motivation_score","internet_access","tutoring","extracurricular",
    "parental_edu_enc","family_income_enc","teacher_quality_enc",
]

def prepare(df):
    X = df[FEATURE_COLS].copy()
    y = df["final_grade"].copy()
    X["study_x_attend"]    = X["study_hours"]*X["attendance_pct"]/100
    X["prev_x_motivation"] = X["prev_grade"]*X["motivation_score"]/10
    X["support_score"]     = X["internet_access"]+X["tutoring"]+X["parental_edu_enc"]+X["family_income_enc"]
    return X, y

@st.cache_resource(show_spinner=False)
def train_models():
    df   = generate_dataset()
    X, y = prepare(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    sc   = StandardScaler()
    Xtr  = sc.fit_transform(X_tr)
    Xte  = sc.transform(X_te)

    gb_cv = GridSearchCV(GradientBoostingRegressor(random_state=SEED),
        {"n_estimators":[100,200],"learning_rate":[0.05,0.10],"max_depth":[3,4],"subsample":[0.8,1.0]},
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)
    rf_cv = GridSearchCV(RandomForestRegressor(random_state=SEED,n_jobs=-1),
        {"n_estimators":[100,200],"max_depth":[None,10,20],"min_samples_split":[2,5]},
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1)

    gb_cv.fit(Xtr, y_tr); rf_cv.fit(Xtr, y_tr)
    ens = VotingRegressor([("gb",gb_cv.best_estimator_),("rf",rf_cv.best_estimator_)],weights=[0.55,0.45])
    ens.fit(Xtr, y_tr)

    p_gb  = gb_cv.predict(Xte)
    p_rf  = rf_cv.predict(Xte)
    p_ens = ens.predict(Xte)

    return {
        "scaler": sc, "gb": gb_cv, "rf": rf_cv, "ens": ens,
        "df": df, "X": X, "y": y,
        "X_te": Xte, "y_te": y_te,
        "p_gb": p_gb, "p_rf": p_rf, "p_ens": p_ens,
        "importances": gb_cv.best_estimator_.feature_importances_,
        "feature_names": list(X.columns),
        "r2_gb":  r2_score(y_te, p_gb),
        "r2_rf":  r2_score(y_te, p_rf),
        "r2_ens": r2_score(y_te, p_ens),
        "rmse_baseline": rmse(y, np.full(len(y), y.mean())),
        "rmse_ens": rmse(y_te, p_ens),
    }

def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()

def grade_band(g):
    if g >= 80: return ("Excellent 🏆", "#065f46", "#10b981")
    if g >= 65: return ("Good 👍",       "#1e3a5f", "#3b82f6")
    if g >= 50: return ("Average 📘",    "#713f12", "#f59e0b")
    return             ("At-Risk ⚠️",   "#7f1d1d", "#ef4444")


# ═══════════════════════════════════════════════════════════════
#  APP
# ═══════════════════════════════════════════════════════════════
def main():
    # ── Hero ──────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-banner">
      <div class="hero-title">🎓 Student Performance Measurement System</div>
      <div class="hero-sub">Predict academic outcomes using ensemble machine learning</div>
      <div style="margin-top:1rem">
        <span class="hero-badge">Python</span>
        <span class="hero-badge">Pandas</span>
        <span class="hero-badge">Scikit-learn</span>
        <span class="hero-badge">Matplotlib</span>
        <span class="hero-badge">Gradient Boosting</span>
        <span class="hero-badge">Random Forest</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar inputs ────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🎛️ Student Profile")
        st.markdown("---")

        st.markdown("### 📚 Academic")
        study   = st.slider("Study Hours / Day",  0.5, 10.0, 5.0, 0.5)
        attend  = st.slider("Attendance (%)",      30.0,100.0, 80.0, 1.0)
        prev    = st.slider("Previous Grade",      20.0,100.0, 65.0, 1.0)

        st.markdown("### 🧠 Behavioural")
        sleep   = st.slider("Sleep Hours / Night", 3.0, 10.0, 7.0, 0.5)
        motiv   = st.slider("Motivation Score",     1,   10,    7,   1)

        st.markdown("### 🏫 Support Factors")
        internet= st.selectbox("Internet Access",   ["Yes","No"])
        tutor   = st.selectbox("Has Tutoring",      ["Yes","No"])
        extra   = st.selectbox("Extracurricular",   ["Yes","No"])
        par_edu = st.selectbox("Parental Education",["None","High School","Bachelor","Master"])
        income  = st.selectbox("Family Income",     ["Low","Medium","High"])
        teacher = st.selectbox("Teacher Quality",   ["Low","Medium","High"])

        st.markdown("---")
        predict_btn = st.button("🔮  Predict Performance")

    # ── Training ──────────────────────────────────────────────
    with st.spinner("Training ensemble model… (first run only)"):
        m = train_models()

    # ── Model metrics row ─────────────────────────────────────
    impr = (m["rmse_baseline"] - m["rmse_ens"]) / m["rmse_baseline"] * 100
    df   = m["df"]
    at_risk_pct = (df["final_grade"]<50).mean()*100

    st.markdown(f"""
    <div class="metric-grid">
      <div class="metric-card">
        <div class="metric-label">Dataset Size</div>
        <div class="metric-value v-blue">500</div>
        <div class="metric-delta" style="color:#94a3b8">student records</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Ensemble R²</div>
        <div class="metric-value v-green">{m['r2_ens']:.3f}</div>
        <div class="metric-delta" style="color:#34d399">↑ {impr:.1f}% over baseline</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Ensemble RMSE</div>
        <div class="metric-value v-amber">{m['rmse_ens']:.2f}</div>
        <div class="metric-delta" style="color:#94a3b8">grade points error</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Grade Mean</div>
        <div class="metric-value v-blue">{df['final_grade'].mean():.1f}</div>
        <div class="metric-delta" style="color:#94a3b8">σ = {df['final_grade'].std():.1f}</div>
      </div>
      <div class="metric-card">
        <div class="metric-label">At-Risk Students</div>
        <div class="metric-value v-pink">{at_risk_pct:.1f}%</div>
        <div class="metric-delta" style="color:#f472b6">grade &lt; 50</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Prediction ────────────────────────────────────────────
    if predict_btn:
        edu_map    = {"None":0,"High School":1,"Bachelor":2,"Master":3}
        inc_map    = {"Low":0,"Medium":1,"High":2}
        row = {
            "study_hours":         study,
            "attendance_pct":      attend,
            "prev_grade":          prev,
            "sleep_hours":         sleep,
            "motivation_score":    float(motiv),
            "internet_access":     1.0 if internet=="Yes" else 0.0,
            "tutoring":            1.0 if tutor=="Yes" else 0.0,
            "extracurricular":     1.0 if extra=="Yes" else 0.0,
            "parental_edu_enc":    float(edu_map[par_edu]),
            "family_income_enc":   float(inc_map[income]),
            "teacher_quality_enc": float(inc_map[teacher]),
        }
        xdf = pd.DataFrame([row])
        xdf["study_x_attend"]    = xdf["study_hours"]*xdf["attendance_pct"]/100
        xdf["prev_x_motivation"] = xdf["prev_grade"]*xdf["motivation_score"]/10
        xdf["support_score"]     = (xdf["internet_access"]+xdf["tutoring"]+
                                    xdf["parental_edu_enc"]+xdf["family_income_enc"])
        Xs = m["scaler"].transform(xdf)
        pred = float(m["ens"].predict(Xs)[0])
        pred = max(0, min(100, pred))
        band, bg, fg = grade_band(pred)

        st.markdown(f"""
        <div class="pred-result">
          <div class="pred-label">Predicted Final Grade</div>
          <div class="pred-score">{pred:.1f}</div>
          <div class="pred-label">out of 100</div>
          <span class="pred-grade-band"
                style="background:{bg};color:{fg};border:1px solid {fg}">
            {band}
          </span>
        </div>
        """, unsafe_allow_html=True)

        if pred < 50:
            st.markdown(f"""
            <div class="risk-high">⚠️ This student is at risk.
            Key interventions: increase study hours, improve attendance,
            consider tutoring support.</div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="risk-low">✅ Student is on track.
            Maintaining current study habits and attendance will sustain
            or improve performance.</div>""", unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Analytics Dashboard")
    col1, col2 = st.columns(2)

    # Grade distribution
    with col1:
        st.markdown('<div class="section-card"><div class="section-title">📈 Grade Distribution</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6,3.5), facecolor="#1e293b")
        ax.set_facecolor("#1e293b")
        ax.hist(df["final_grade"], bins=26, color="#3b82f6", edgecolor="#1e293b", alpha=0.85)
        ax.axvline(df["final_grade"].mean(), color="#f472b6", lw=2, ls="--",
                   label=f"Mean {df['final_grade'].mean():.1f}")
        ax.axvline(50, color="#f59e0b", lw=1.5, ls=":", label="At-Risk Threshold")
        ax.set_xlabel("Final Grade", color="#94a3b8", fontsize=9)
        ax.set_ylabel("Count",       color="#94a3b8", fontsize=9)
        ax.tick_params(colors="#64748b", labelsize=8)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.legend(fontsize=8, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")
        fig.tight_layout(pad=1.2)
        b64 = fig_to_base64(fig); plt.close()
        st.markdown(f'<img src="data:image/png;base64,{b64}" style="width:100%;border-radius:10px">', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Feature importance
    with col2:
        st.markdown('<div class="section-card"><div class="section-title">🔍 Feature Importance</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6,3.5), facecolor="#1e293b")
        ax.set_facecolor("#1e293b")
        imp   = m["importances"]
        names = m["feature_names"]
        idx   = np.argsort(imp)[-12:]
        colors = plt.cm.Blues(np.linspace(0.4,0.9,len(idx)))
        ax.barh([names[i] for i in idx], imp[idx], color=colors, edgecolor="#1e293b")
        ax.set_xlabel("Importance Score", color="#94a3b8", fontsize=9)
        ax.tick_params(colors="#94a3b8", labelsize=7.5)
        for sp in ax.spines.values(): sp.set_color("#334155")
        fig.tight_layout(pad=1.2)
        b64 = fig_to_base64(fig); plt.close()
        st.markdown(f'<img src="data:image/png;base64,{b64}" style="width:100%;border-radius:10px">', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    col3, col4 = st.columns(2)

    # Actual vs Predicted
    with col3:
        st.markdown('<div class="section-card"><div class="section-title">🎯 Actual vs Predicted</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6,3.5), facecolor="#1e293b")
        ax.set_facecolor("#1e293b")
        ax.scatter(m["y_te"], m["p_ens"], alpha=0.45, s=18, color="#34d399", edgecolors="none")
        lo = min(m["y_te"].min(), m["p_ens"].min())-2
        hi = max(m["y_te"].max(), m["p_ens"].max())+2
        ax.plot([lo,hi],[lo,hi],"--",color="#f472b6",lw=1.8,label="Perfect fit")
        ax.set_xlabel("Actual Grade",    color="#94a3b8", fontsize=9)
        ax.set_ylabel("Predicted Grade", color="#94a3b8", fontsize=9)
        ax.tick_params(colors="#64748b", labelsize=8)
        for sp in ax.spines.values(): sp.set_color("#334155")
        ax.legend(fontsize=8, facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")
        fig.tight_layout(pad=1.2)
        b64 = fig_to_base64(fig); plt.close()
        st.markdown(f'<img src="data:image/png;base64,{b64}" style="width:100%;border-radius:10px">', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # R² comparison
    with col4:
        st.markdown('<div class="section-card"><div class="section-title">📊 Model R² Comparison</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6,3.5), facecolor="#1e293b")
        ax.set_facecolor("#1e293b")
        models = ["Gradient\nBoosting","Random\nForest","Ensemble"]
        scores = [m["r2_gb"], m["r2_rf"], m["r2_ens"]]
        clrs   = ["#3b82f6","#34d399","#f472b6"]
        bars   = ax.bar(models, scores, color=clrs, edgecolor="#1e293b", width=0.5)
        for b,v in zip(bars,scores):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                    f"{v:.3f}", ha="center", fontsize=9,
                    fontweight="bold", color="#e2e8f0")
        ax.set_ylim(0,1.1); ax.set_ylabel("R² Score", color="#94a3b8", fontsize=9)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for sp in ax.spines.values(): sp.set_color("#334155")
        fig.tight_layout(pad=1.2)
        b64 = fig_to_base64(fig); plt.close()
        st.markdown(f'<img src="data:image/png;base64,{b64}" style="width:100%;border-radius:10px">', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Data Table ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🗃️ Dataset Sample")
    st.dataframe(
        df.head(15).style
          .background_gradient(subset=["final_grade"], cmap="Blues")
          .format({"final_grade": "{:.2f}"}),
        use_container_width=True,
    )

    # ── Footer ────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center;padding:2rem 0 1rem;color:#475569;font-size:0.82rem">
      Built by <strong style="color:#7dd3fc">Kumaran M</strong> ·
      Stack: Python · Pandas · Scikit-learn · Matplotlib · Streamlit
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()