"""Streamlit interface for exploring, comparing, and using wine classifiers."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

from src.data_utils import FEATURE_DESCRIPTIONS, load_wine_data
from src.modeling import MODEL_NAMES, train_and_evaluate_models


ROOT = Path(__file__).parent
ARTIFACT_PATH = ROOT / "models" / "wine_models.joblib"

st.set_page_config(page_title="Wine Classifier Lab Notes", page_icon="◒", layout="wide", initial_sidebar_state="expanded")

with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="brand-mark">W</span><span><b>FIELDNOTES</b><small>Machine learning studio</small></span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-label">WORKSPACE</div>', unsafe_allow_html=True)
    dark_mode = st.toggle("Dark theme", key="dark_appearance")
    section = st.radio(
        "Pages",
        ["Overview", "Explore the data", "Compare models", "Try a prediction", "How it works"],
    )
    st.markdown('<div class="sidebar-foot"><span class="status-dot"></span> Wine dataset <b>·</b> 178 samples</div>', unsafe_allow_html=True)

if dark_mode:
    page, panel, sidebar, ink, muted, line, accent = (
        "#141513", "#1d1f1c", "#191a18", "#eeeae3", "#b7b2a9", "#353733", "#d28c7d"
    )
else:
    page, panel, sidebar, ink, muted, line, accent = (
        "#f5f4f0", "#ffffff", "#eeede8", "#282824", "#716f68", "#e0dfd9", "#80524a"
    )

st.markdown(
    f"""
    <style>
    :root {{ --page:{page}; --panel:{panel}; --sidebar:{sidebar}; --ink:{ink}; --muted:{muted}; --line:{line}; --accent:{accent}; }}
    .stApp, [data-testid="stAppViewContainer"] {{ background:var(--page); color:var(--ink); }}
    [data-testid="stHeader"] {{ background:transparent; }}
    [data-testid="stSidebar"] {{ background:var(--sidebar); border-right:1px solid var(--line); }}
    [data-testid="stSidebar"] > div:first-child {{ padding:1.15rem .9rem 1rem; }}
    .block-container {{ max-width:1440px; padding:1.35rem clamp(1.1rem,3vw,2.8rem) 4rem; }}
    h1,h2,h3 {{ color:var(--ink); font-family:Inter,"Segoe UI",Arial,sans-serif; letter-spacing:-.035em; }}
    h1 {{ font-size:clamp(2rem,3vw,2.8rem)!important; font-weight:650!important; }}
    h2 {{ font-size:1.45rem!important; font-weight:620!important; }}
    h3 {{ font-size:1.05rem!important; font-weight:620!important; }}
    p, label {{ color:var(--ink); }}
    .brand {{ display:flex; align-items:center; gap:.7rem; padding:.3rem .45rem 1.45rem; color:var(--ink); }}
    .brand-mark {{ display:grid; place-items:center; width:2.25rem; height:2.25rem; border-radius:10px; background:#252722; color:#f6f5f0; font:700 1.05rem Georgia,serif; }}
    .brand b {{ display:block; letter-spacing:.13em; font-size:.73rem; }}
    .brand small {{ display:block; color:var(--muted); font-size:.72rem; margin-top:.12rem; }}
    .side-label {{ color:var(--muted); font-size:.64rem; letter-spacing:.15em; font-weight:700; padding:.1rem .5rem .45rem; }}
    [data-testid="stSidebar"] [role="radiogroup"] {{ gap:.22rem; }}
    [data-testid="stSidebar"] [role="radiogroup"] label {{ border-radius:8px; padding:.48rem .55rem; transition:background .15s ease; }}
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background:var(--line); }}
    [data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size:.87rem; }}
    .sidebar-foot {{ position:relative; margin:2rem .3rem 0; padding:.75rem .65rem; border:1px solid var(--line); border-radius:9px; color:var(--muted); font-size:.72rem; }}
    .sidebar-foot b {{ color:var(--muted); padding:0 .15rem; }}
    .status-dot {{ display:inline-block; width:7px; height:7px; background:#739677; border-radius:50%; margin-right:.35rem; }}
    .topline {{ display:flex; align-items:center; justify-content:space-between; gap:1rem; margin-bottom:.55rem; color:var(--muted); font-size:.7rem; letter-spacing:.14em; font-weight:700; text-transform:uppercase; }}
    .topline span:last-child {{ letter-spacing:.02em; text-transform:none; font-weight:500; }}
    .project-hero {{ position:relative; overflow:hidden; padding:clamp(1.45rem,3.5vw,2.65rem); margin:0 0 1.35rem; border-radius:16px; background:#252722; color:#f8f6f0; box-shadow:0 10px 28px rgba(30,32,28,.10); }}
    .project-hero:after {{ content:""; position:absolute; width:250px; height:250px; right:-65px; top:-105px; border:1px solid rgba(245,241,229,.13); border-radius:50%; box-shadow:0 0 0 28px rgba(245,241,229,.035),0 0 0 58px rgba(245,241,229,.025); }}
    .project-kicker {{ color:#d5a394; font:700 .68rem/1.4 "Segoe UI",sans-serif; letter-spacing:.17em; text-transform:uppercase; margin-bottom:.7rem; }}
    .project-hero h1 {{ color:#faf8f2; font-size:clamp(2rem,4vw,3.15rem); line-height:1.08; margin:0; max-width:760px; }}
    .project-hero p {{ color:#c9c8c1; font-size:1rem; margin:.7rem 0 0; max-width:650px; }}
    .hero-meta {{ display:flex; flex-wrap:wrap; gap:.45rem; margin-top:1.25rem; }}
    .hero-meta span {{ border:1px solid rgba(255,255,255,.17); border-radius:99px; padding:.34rem .65rem; color:#e6e2d9; font-size:.7rem; }}
    [data-testid="stMetric"] {{ background:var(--panel); border:1px solid var(--line); border-radius:11px; padding:.95rem 1.05rem; box-shadow:0 2px 8px rgba(25,25,20,.025); }}
    [data-testid="stMetricLabel"] p {{ color:var(--muted); font-size:.75rem; }}
    [data-testid="stMetricValue"] {{ font-size:1.8rem; font-weight:650; letter-spacing:-.04em; }}
    [data-testid="stDataFrame"], [data-testid="stExpander"] {{ border-color:var(--line); border-radius:10px; }}
    [data-testid="stAlert"] {{ border-radius:10px; }}
    [data-testid="stPlotlyChart"], [data-testid="stImage"] {{ border-radius:10px; }}
    .section-note {{ color:var(--muted); font-size:.88rem; margin-top:-.45rem; margin-bottom:1.1rem; }}
    .eyebrow {{ color:var(--muted); font-size:.68rem; text-transform:uppercase; letter-spacing:.13em; font-weight:700; }}
    @media(max-width:700px) {{ .block-container {{ padding-top:1rem; }} .project-hero {{ border-radius:12px; }} .topline span:last-child {{ display:none; }} }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_results():
    """Load saved experiment results, or create them on the first app launch."""
    try:
        if ARTIFACT_PATH.exists():
            from joblib import load

            return load(ARTIFACT_PATH)
        return train_and_evaluate_models(ARTIFACT_PATH)
    except Exception as error:  # Give a useful message instead of a long traceback.
        st.error(f"Could not load or train the models: {error}")
        st.stop()


results = get_results()
wine = load_wine_data()

st.markdown(
    f"""
    <div class="topline"><span>Model workspace&nbsp; / &nbsp;{section}</span><span>Experiment 01&nbsp; · &nbsp;UCI Wine recognition data</span></div>
    <div class="project-hero">
      <div class="project-kicker">A small machine-learning study</div>
      <h1>Can chemistry tell these cultivars apart?</h1>
      <p>Explore the measurements, compare three classifiers on the same held-out samples, and try a prediction of your own.</p>
      <div class="hero-meta"><span>178 wine samples</span><span>13 chemical measurements</span><span>3 cultivar classes</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if section == "Overview":
    left, right = st.columns([1.25, .75], gap="large")
    with left:
        st.markdown('<div class="eyebrow">The study</div>', unsafe_allow_html=True)
        st.subheader("A classification problem, made tangible")
        st.write("The dataset records chemical measurements for wines from three cultivars. We train each model on one part of the data, then see how well it identifies samples it has not seen before.")
        st.markdown("**The target:** the cultivar group recorded in the dataset — " + ", ".join(wine.target_names) + ".")
    with right:
        st.markdown('<div class="eyebrow">At a glance</div>', unsafe_allow_html=True)
        st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
        st.metric("Samples in dataset", len(wine.data))
        st.markdown("<div style='height:.55rem'></div>", unsafe_allow_html=True)
        st.metric("Features per sample", len(wine.feature_names))
    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    st.subheader("A quick tour")
    tour = st.columns(3, gap="medium")
    for col, number, title, detail in zip(
        tour,
        ["01", "02", "03"],
        ["Explore", "Compare", "Predict"],
        ["See the feature ranges and class balance.", "Review held-out scores and where errors occur.", "Adjust measurements and inspect class probabilities."],
    ):
        with col:
            st.markdown(f"<div style='height:100%;min-height:122px;background:{panel};border:1px solid {line};border-radius:11px;padding:1rem 1.05rem'><div style='color:{accent};font-size:.7rem;letter-spacing:.12em;font-weight:700'>{number} &nbsp; / &nbsp; WORKFLOW</div><div style='font-size:1.05rem;font-weight:650;margin:.55rem 0 .25rem'>{title}</div><div style='color:{muted};font-size:.82rem'>{detail}</div></div>", unsafe_allow_html=True)
    st.markdown("<div style='height:.55rem'></div>", unsafe_allow_html=True)
    st.info("This is a teaching dataset. Predictions describe cultivar labels in this dataset; they do not assess a wine’s quality, authenticity, safety, or taste.")

elif section == "Explore the data":
    st.header("Explore the data")
    left, middle, right = st.columns(3)
    left.metric("Samples", len(wine.data))
    middle.metric("Features", len(wine.feature_names))
    right.metric("Target classes", len(wine.target_names))

    frame = pd.DataFrame(wine.data, columns=wine.feature_names)
    frame["class"] = [wine.target_names[index] for index in wine.target]
    st.subheader("First ten samples")
    st.dataframe(frame.head(10), width="stretch")
    st.subheader("What was measured")
    descriptions = pd.DataFrame(
        [{"feature": name, "description": FEATURE_DESCRIPTIONS.get(name, "Dataset measurement.")}
         for name in wine.feature_names]
    )
    st.dataframe(descriptions, width="stretch", hide_index=True)
    st.caption("The dataset provides these measurement names; values use different units and scales.")
    st.subheader("Basic statistics")
    st.dataframe(frame.describe().T, width="stretch")
    st.subheader("Data checks")
    st.write(f"Missing feature values: **{int(frame.isna().sum().sum())}**")
    st.write("Class counts:")
    class_counts = frame["class"].value_counts().rename_axis("cultivar").to_frame("samples")
    st.bar_chart(class_counts)

elif section == "Compare models":
    st.header("Compare models")
    st.write("Each model sees the same stratified split. Scores below come from the held-out test samples.")
    metrics = results["metrics"]
    score_frame = pd.DataFrame(metrics).T.rename_axis("model").reset_index()
    display_names = {
        "accuracy": "Accuracy",
        "precision_macro": "Macro precision",
        "recall_macro": "Macro recall",
        "f1_macro": "Macro F1",
    }
    readable_scores = score_frame.rename(columns=display_names)
    st.dataframe(
        readable_scores.style.format({label: "{:.3f}" for label in display_names.values()}),
        width="stretch",
        hide_index=True,
    )
    st.subheader("Scores at a glance")
    chart = readable_scores.set_index("model")[list(display_names.values())]
    st.bar_chart(chart, y_label="Test score")
    best_model = max(metrics, key=lambda name: metrics[name]["f1_macro"])
    st.info(f"On this split, **{best_model}** has the highest macro F1. Macro F1 gives each cultivar equal weight. A different split could produce different scores.")

    st.subheader("Confusion matrices")
    columns = st.columns(len(MODEL_NAMES))
    for column, name in zip(columns, MODEL_NAMES):
        with column:
            fig, ax = plt.subplots(figsize=(4, 3.5))
            ConfusionMatrixDisplay.from_predictions(
                results["y_test"], results["predictions"][name],
                display_labels=wine.target_names, cmap="Greys", colorbar=False, ax=ax,
            )
            ax.set_title(name)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
    with st.expander("Classification reports"):
        for name in MODEL_NAMES:
            st.markdown(f"**{name}**")
            st.code(results["reports"][name])

elif section == "Try a prediction":
    st.header("Try a prediction")
    st.write("The sliders start at each feature’s dataset average. Change a few values and see whether the predicted cultivar changes.")
    selected_model = st.selectbox("Trained model", MODEL_NAMES)
    averages = pd.DataFrame(wine.data, columns=wine.feature_names).mean()
    values = []
    with st.form("prediction_form"):
        columns = st.columns(3)
        for index, feature in enumerate(wine.feature_names):
            minimum = float(wine.data[:, index].min())
            maximum = float(wine.data[:, index].max())
            default = float(averages.iloc[index])
            with columns[index % 3]:
                values.append(st.slider(feature, minimum, maximum, default, key=f"feature_{index}"))
        submitted = st.form_submit_button("Run prediction")
    if submitted:
        model = results["models"][selected_model]
        prediction = int(model.predict([values])[0])
        st.success(f"Predicted cultivar: **{wine.target_names[prediction]}**")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([values])[0]
            st.write("Model confidence (estimated class probabilities):")
            st.bar_chart(pd.Series(probabilities, index=wine.target_names, name="probability"))
            st.caption("These probabilities are model estimates, not guarantees that a prediction is correct.")
    st.info("This demonstration predicts one of the dataset's cultivar classes. It is not a real-world wine quality or safety assessment.")

elif section == "How it works":
    st.header("How it works")
    st.markdown("**Data → Split → Fit → Check → Predict**")
    st.write("1. **Data:** scikit-learn supplies the 13 measurements and the known cultivar label for each sample.")
    st.write("2. **Split:** the examples are divided into training and test groups. The test group is kept aside for the final comparison.")
    st.write("3. **Fit:** each pipeline learns a scaler and a classifier from the training group. The scaler is inside the pipeline so new measurements follow the same steps.")
    st.write("4. **Check:** predictions for the test group are compared with its known labels using scores and confusion matrices.")
    st.write("5. **Predict:** the fitted pipeline takes slider values and returns one of the dataset’s cultivar labels.")
    st.warning("If the scaler learned from the test group, even indirectly, the evaluation could look better than it should. That is data leakage.")
