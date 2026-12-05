"""Train and evaluate all classifiers, then save reusable model pipelines."""

from pathlib import Path

from src.modeling import train_and_evaluate_models


if __name__ == "__main__":
    artifact_path = Path(__file__).parent / "models" / "wine_models.joblib"
    results = train_and_evaluate_models(artifact_path)
    print("Evaluation metrics on the held-out test split:")
    for model_name, scores in results["metrics"].items():
        formatted = ", ".join(f"{name}={score:.3f}" for name, score in scores.items())
        print(f"- {model_name}: {formatted}")
    best = max(results["metrics"], key=lambda name: results["metrics"][name]["f1_macro"])
    print(f"Best macro F1 on this split: {best}")
    print(f"Saved trained pipelines to: {artifact_path}")
