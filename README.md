# Heart Disease Prediction (KNN, scikit-learn)

A clinical classification project that predicts whether a patient is likely to have heart disease, using a K-nearest neighbours model on a dataset of 918 patients. This started as a Dataquest guided project, which I worked through to practise the full supervised learning workflow on clinical data: exploration, cleaning, feature selection, scaling and tuning.

## What it does

- Explores the dataset (11 clinical features such as age, sex, chest pain type, resting blood pressure, cholesterol, maximum heart rate and ST slope) with descriptive statistics and grouped count plots.
- Cleans clinically impossible values: removes the single row with a resting blood pressure of 0, and imputes the 172 zero cholesterol values with group medians (separately for patients with and without heart disease).
- Selects features by their correlation with the target, keeping the strongest predictors (ST slope, exercise-induced angina, Oldpeak and sex).
- One-hot encodes categorical variables and scales features with `MinMaxScaler`.
- Trains a KNN classifier, then tunes `k` and the distance metric with cross-validated `GridSearchCV`.

## Results

| Stage | Accuracy |
|-------|----------|
| Best single-feature model (ST slope) | ~82% |
| Multi-feature scaled KNN | ~83% |
| After GridSearchCV tuning (k = 19, Minkowski), test set | ~87% |

The tuned model reaches about 87% accuracy on the held-out test set.

## A caveat

The dataset is heavily imbalanced by sex, with 724 male and 193 female patients. Because sex is one of the model's features, this imbalance can bias performance and limits how well the model would generalise to a more balanced population, so the test accuracy should be read with that in mind.

## How to run

Run `heart_disease_knn.ipynb` with `heart_disease_prediction.csv` in the same folder.

## Tech stack

Python, pandas, scikit-learn (KNeighborsClassifier, GridSearchCV, MinMaxScaler), seaborn, matplotlib.
