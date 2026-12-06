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

st.set_page_config(page_title="Wine Classifier Lab Notes", page_icon="🧪", layout="wide")

with st.sidebar:
    st.markdown("### Wine / ML notebook")
    dark_mode = st.toggle("Dark appearance", key="dark_appearance")
    section = st.radio(
        "Go to",
        ["Overview", "Explore the data", "Compare models", "Try a prediction", "How it works"],
    )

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
    .stApp {{ background: {page}; color: {ink}; }}
    [data-testid="stAppViewContainer"] {{ background: {page}; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{ background: {sidebar}; border-right: 1px solid {line}; }}
    .block-container {{ max-width: 1320px; padding-top: 2.1rem; padding-bottom: 4rem; }}
    h1, h2, h3 {{ color: {ink}; font-family: "Segoe UI", Arial, sans-serif; letter-spacing: -0.025em; }}
    .project-hero {{ padding: 1.25rem 0 1.45rem; margin-bottom: 1.35rem; border-bottom: 1px solid {line}; }}
    .project-kicker {{ color: {accent}; font: 700 0.72rem/1.4 "Segoe UI", sans-serif; letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 0.5rem; }}
    .project-hero h1 {{ color: {ink}; font-size: clamp(2rem, 4vw, 3rem); margin: 0; }}
    .project-hero p {{ color: {muted}; font-size: 1rem; margin: 0.6rem 0 0; }}
    [data-testid="stMetric"] {{ background: {panel}; border: 1px solid {line}; border-radius: 8px; padding: 0.85rem 1rem; }}
    [data-testid="stDataFrame"], [data-testid="stExpander"] {{ border-color: {line}; }}
    [data-testid="stAlert"] {{ border-radius: 8px; }}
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
    """
    <div class="project-hero">
      <div class="project-kicker">A small machine-learning study</div>
      <h1>Wine Classifier Lab Notes</h1>
      <p>Three classifiers, thirteen measurements, and one held-out test split.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if section == "Overview":
    st.header("The question")
    st.write(
        "Can measurements of a wine sample help distinguish which of three cultivars it belongs to? "
        "Here, three classifiers get the same examples and the same train/test split. The app compares "
        "their predictions, then lets you try the saved models with your own slider values."
    )
    stats = st.columns(3)
    stats[0].metric("Wine samples", len(wine.data))
    stats[1].metric("Measurements", len(wine.feature_names))
    stats[2].metric("Cultivars", len(wine.target_names))
    st.subheader("What the label means")
    st.write("The target is the cultivar group recorded in this small research dataset: " + ", ".join(wine.target_names) + ".")
    st.info(
        "This is a classroom-style dataset demo. The prediction is not a judgment of a wine’s quality, "
        "authenticity, safety, or taste."
    )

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
