# ML Model Comparison & Prediction Studio

A beginner-friendly Streamlit project that trains three classifiers on the Wine dataset included with scikit-learn, compares their held-out predictions, and lets you try predictions from the saved models.

## Problem statement

The project explores whether measurements of chemical properties can be used to classify a wine sample into one of three cultivars in the dataset. It demonstrates a basic, honest machine-learning workflow from data exploration through prediction.

## Objectives

- Explore the dataset and check its structure and missing values.
- Train Logistic Regression, Decision Tree, and Random Forest classifiers.
- Compare them on the same test examples using several metrics.
- Explain predictions with score charts and confusion matrices.
- Reuse trained pipelines for interactive predictions.

## Dataset

The data comes from `sklearn.datasets.load_wine`. It contains 178 samples, 13 numeric measurements, and three cultivar classes. The measurements include alcohol, color intensity, and other chemical properties. The data is bundled with scikit-learn; no download, paid data, API, or key is needed.

## Technologies

Python, NumPy, Pandas, scikit-learn, Matplotlib, Streamlit, joblib, and Git.

## Machine-learning workflow

1. Load the bundled data and inspect feature values, summary statistics, and class counts.
2. Make a stratified 80/20 train/test split with random seed 42. Stratification keeps class proportions similar in both sets.
3. Fit a scikit-learn pipeline for each model. The scaler learns its settings from training data as part of `fit`, preventing test data from influencing preprocessing.
4. Predict the held-out test labels and calculate metrics from those predictions.
5. Save the fitted pipelines and experiment results to `models/wine_models.joblib`.
6. Load the saved pipelines in the app to predict the class for user-entered measurements.

## Algorithms compared

- **Logistic Regression:** a relatively simple linear classifier that estimates class probabilities. Scaling is important because its optimization depends on feature scale.
- **Decision Tree:** learns a sequence of feature-based questions. It is easy to visualize conceptually, but a deep tree can overfit its training examples.
- **Random Forest:** combines many decision trees trained with randomness. The group often generalizes better than one tree, at the cost of being less simple to explain.

All three use the same split, features, and preprocessing pipeline. The scaler does not materially change tree split behavior, but keeping one consistent pipeline shape makes the training and prediction path easier to follow.

## Evaluation methodology

Metrics are computed on the held-out test split, which is not used to fit the scaler or classifier. Accuracy is the fraction of all predictions that are correct. Precision measures how often predictions for a class are correct; recall measures how many actual examples of a class were found. Macro precision, recall, and F1 calculate each class's score separately and average the classes equally. F1 balances precision and recall. Confusion matrices show actual versus predicted classes, and classification reports provide per-class detail.

Results are calculated when you run the code; no scores are hardcoded. A single split is useful for a beginner demonstration but is not a precise estimate of performance on all future data.

## Installation

Python 3.10 or newer is recommended. Use the commands for the terminal you opened; PowerShell and Command Prompt activate virtual environments differently.

**PowerShell:**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again. Alternatively, call `.venv\Scripts\python.exe -m pip ...` without activating the environment.

**Command Prompt (the `C:\...>` terminal):**

```bat
py -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

You can skip activation in either terminal by using the virtual environment's Python directly: `.venv\Scripts\python.exe -m pip install -r requirements.txt`, then `.venv\Scripts\python.exe train.py`.

## Train the models

```powershell
python train.py
```

This prints calculated test metrics and saves pipelines and results to `models/wine_models.joblib`. That generated file is ignored by Git; run the script again after cloning.

## Launch the application

```powershell
streamlit run app.py
```

The first application launch trains and saves the models automatically if the artifact is missing. Use the sidebar to explore the data, compare the models, make predictions, and read the workflow explanation.

## Publish to GitHub

After creating an empty repository on GitHub, run these commands from this project folder (replace the URL with your repository URL):

```powershell
git init
git add .
git commit -m "Build wine model comparison studio"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

The `.gitignore` keeps the virtual environment and generated model artifact out of Git. A person cloning the repository can recreate the model by running `python train.py`.

## Screenshots

Screenshots will be added here after capturing the real running application.

## Limitations

- This is a small, historical, curated dataset, not a sample of all wines.
- Test metrics depend on one random split and do not promise future performance.
- The app predicts a dataset cultivar label; it does not estimate quality, authenticity, safety, or taste.
- Prediction sliders constrain measurements to the dataset's observed range and cannot represent every possible sample.
- Model confidence values are estimates and may not be calibrated probabilities.

## Future improvements

- Add cross-validation for a more stable comparison.
- Let users upload a properly formatted CSV and validate its columns.
- Add feature-distribution visualizations and feature importance with a discussion of its limitations.
- Add automated checks and a short notebook for guided exploration.
