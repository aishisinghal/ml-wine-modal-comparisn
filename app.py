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

st.set_page_config(page_title="Wine Model Studio", page_icon="🍷", layout="wide")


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

st.title("🍷 ML Model Comparison & Prediction Studio")
st.caption("A beginner-friendly look at how three classifiers learn from the scikit-learn Wine dataset.")

with st.sidebar:
    st.header("Explore the project")
    section = st.radio(
        "Choose a section",
        ["Project Overview", "Dataset Explorer", "Model Comparison", "Prediction Interface", "How It Works"],
    )

if section == "Project Overview":
    st.header("Project Overview")
    st.write(
        "Can a computer classify a wine sample from measurements of its chemical properties? "
        "This project trains three common classification algorithms on a small, labeled dataset "
        "and compares their predictions on data they did not train on."
    )
    st.info(
        "This is a demonstration using a public research dataset. It does not assess wine quality, "
        "authenticity, safety, or suitability for drinking."
    )
    st.metric("Samples", len(wine.data))
    st.metric("Measured features", len(wine.feature_names))
    st.metric("Wine classes", len(wine.target_names))
    st.write("The three target labels are: " + ", ".join(wine.target_names) + ".")

elif section == "Dataset Explorer":
    st.header("Dataset Explorer")
    left, middle, right = st.columns(3)
    left.metric("Samples", len(wine.data))
    middle.metric("Features", len(wine.feature_names))
    right.metric("Target classes", len(wine.target_names))

    frame = pd.DataFrame(wine.data, columns=wine.feature_names)
    frame["class"] = [wine.target_names[index] for index in wine.target]
    st.subheader("A few rows")
    st.dataframe(frame.head(10), width="stretch")
    st.subheader("Feature descriptions")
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
    st.dataframe(frame["class"].value_counts().rename_axis("class").to_frame("samples"))

elif section == "Model Comparison":
    st.header("Model Comparison")
    st.write("All models use the same stratified train/test split. Metrics are calculated from test-set predictions.")
    metrics = results["metrics"]
    score_frame = pd.DataFrame(metrics).T.rename_axis("model").reset_index()
    st.dataframe(score_frame.style.format({key: "{:.3f}" for key in metrics[MODEL_NAMES[0]]}),
                 width="stretch", hide_index=True)
    st.subheader("Test-set scores")
    metric_names = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    chart = score_frame.set_index("model")[metric_names]
    st.bar_chart(chart, y_label="Score (higher is better)")
    best_model = max(metrics, key=lambda name: metrics[name]["f1_macro"])
    st.info(f"Best macro F1 in this run: **{best_model}**. Macro F1 averages each class equally, which is useful when we want every class to count. The scores describe this one held-out split, not guaranteed future performance.")

    st.subheader("Confusion matrices")
    columns = st.columns(len(MODEL_NAMES))
    for column, name in zip(columns, MODEL_NAMES):
        with column:
            fig, ax = plt.subplots(figsize=(4, 3.5))
            ConfusionMatrixDisplay.from_predictions(
                results["y_test"], results["predictions"][name],
                display_labels=wine.target_names, cmap="Blues", colorbar=False, ax=ax,
            )
            ax.set_title(name)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
    with st.expander("Classification reports"):
        for name in MODEL_NAMES:
            st.markdown(f"**{name}**")
            st.code(results["reports"][name])

elif section == "Prediction Interface":
    st.header("Prediction Interface")
    st.write("Choose measurements below. The sliders start at the dataset's average values; adjust them to try a sample.")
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
        submitted = st.form_submit_button("Predict class")
    if submitted:
        model = results["models"][selected_model]
        prediction = int(model.predict([values])[0])
        st.success(f"Predicted class: **{wine.target_names[prediction]}**")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([values])[0]
            st.write("Model confidence (estimated class probabilities):")
            st.bar_chart(pd.Series(probabilities, index=wine.target_names, name="probability"))
            st.caption("These probabilities are model estimates, not guarantees that a prediction is correct.")
    st.info("This demonstration predicts one of the dataset's cultivar classes. It is not a real-world wine quality or safety assessment.")

elif section == "How It Works":
    st.header("How It Works")
    st.markdown("**Data → Preprocessing → Training → Evaluation → Prediction**")
    st.write("1. **Data:** Load measurements and known cultivar labels from scikit-learn.")
    st.write("2. **Preprocessing:** Split into train and test sets. A StandardScaler learns feature averages and spreads from training data only, then scales the values consistently.")
    st.write("3. **Training:** Each algorithm learns patterns from the training examples. Logistic Regression learns class boundaries; a Decision Tree asks a sequence of feature questions; a Random Forest combines many trees.")
    st.write("4. **Evaluation:** Predict labels for the held-out test examples and compare them with the known labels using several metrics and confusion matrices.")
    st.write("5. **Prediction:** Reuse a saved pipeline to scale new measurements and predict a class.")
    st.warning("The test set is held out until evaluation. Fitting a scaler or choosing a model using test data would leak information and make the reported scores too optimistic.")
