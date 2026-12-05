"""Model definitions and a leakage-safe, reproducible evaluation workflow."""

from pathlib import Path

from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data_utils import load_wine_data


RANDOM_SEED = 42
TEST_SIZE = 0.2
MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest"]


def build_models():
    """Create three pipelines; each scaler is fitted only on training data."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_SEED)),
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", DecisionTreeClassifier(random_state=RANDOM_SEED)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED)),
        ]),
    }


def train_and_evaluate_models(artifact_path=None):
    """Train models, calculate test metrics, and optionally save pipelines/results."""
    dataset = load_wine_data()
    X_train, X_test, y_train, y_test = train_test_split(
        dataset.data, dataset.target, test_size=TEST_SIZE,
        random_state=RANDOM_SEED, stratify=dataset.target,
    )
    models = build_models()
    metrics, predictions, reports, matrices = {}, {}, {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predicted = model.predict(X_test)
        predictions[name] = predicted
        metrics[name] = {
            "accuracy": accuracy_score(y_test, predicted),
            "precision_macro": precision_score(y_test, predicted, average="macro", zero_division=0),
            "recall_macro": recall_score(y_test, predicted, average="macro", zero_division=0),
            "f1_macro": f1_score(y_test, predicted, average="macro", zero_division=0),
        }
        reports[name] = classification_report(y_test, predicted, target_names=dataset.target_names, zero_division=0)
        matrices[name] = confusion_matrix(y_test, predicted)

    results = {
        "models": models,
        "metrics": metrics,
        "predictions": predictions,
        "reports": reports,
        "confusion_matrices": matrices,
        "y_test": y_test,
        "feature_names": dataset.feature_names,
        "target_names": dataset.target_names,
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
    }
    if artifact_path is not None:
        output = Path(artifact_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        dump(results, output)
    return results
