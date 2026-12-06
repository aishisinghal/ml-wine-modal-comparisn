# Wine Classifier Lab Notes

A small Streamlit project for comparing three classifiers on the Wine dataset that comes with scikit-learn. The app shows what the models get right and where they mix up the three cultivar labels, then lets you try a prediction with sliders.

## The question

Can 13 chemical measurements help tell apart the three cultivar groups in this dataset? The project follows the usual supervised-learning steps: inspect labeled examples, hold some examples back, fit models on the rest, and compare their predictions with the labels we already know.

## The data

`sklearn.datasets.load_wine` contains 178 samples, 13 numeric features, and three cultivar classes. It is included in scikit-learn, so there is no separate dataset download.

## Take a look around

- **Overview:** the question, sample count, feature count, and cultivar labels.
- **Explore the data:** sample rows, feature descriptions, summary statistics, class counts, and a missing-value check.
- **Compare models:** test scores, confusion matrices, and classification reports for Logistic Regression, Decision Tree, and Random Forest.
- **Try a prediction:** change the 13 feature sliders and choose which trained model to use.
- **How it works:** a short walkthrough of the training and prediction steps.

## How the comparison is set up

All three models use the same stratified 80/20 train/test split and random seed (`42`). Stratification keeps the class proportions similar in both groups. The scaler is part of each scikit-learn pipeline, so it learns its settings from training examples only. Test examples stay out of fitting and are used to calculate the displayed metrics.

The scores are calculated when the project runs; there are no fixed performance numbers in the app. They describe one held-out split, so a different split may give different results. The test scores are a learning aid, not a promise about future samples.

## Run it on Windows

Open Command Prompt in this folder and install the dependencies in a project virtual environment:

```bat
py -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

In PowerShell, use `.\.venv\Scripts\Activate.ps1` for the activation step instead.

Train the models and print the test scores:

```bat
python train.py
```

This creates `models/wine_models.joblib`, which contains the fitted pipelines and experiment results. The generated file is ignored by Git and can be recreated by running the training script.

Launch the app:

```bat
streamlit run app.py
```

The app also trains the models on its first launch if the saved artifact is missing.

## Screenshots

Add screenshots here after capturing the actual app. No mock screenshots are included.

## Limits

- The dataset is small and curated; it does not represent every wine.
- The scores come from one split and can change with a different split.
- The predicted class is a cultivar label. It does not describe quality, authenticity, safety, or taste.
- Sliders stay within the feature ranges found in this dataset.
- Probability values are model estimates, not guarantees, and may not be calibrated.

## Next things to try

- Use cross-validation to see how stable the model comparison is across multiple splits.
- Add a chart showing how each feature is distributed across cultivars.
- Add CSV input and check that uploaded columns match the expected features.
