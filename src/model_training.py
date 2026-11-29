import os
import joblib
import pandas as pd

from sklearn.model_selection import GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# -----------------------------------
# Load Train and Test Data
# -----------------------------------

train = pd.read_csv("processed_data/train.csv")
test = pd.read_csv("processed_data/test.csv")


X_train = train.drop("ProdTaken", axis=1)
y_train = train["ProdTaken"]

X_test = test.drop("ProdTaken", axis=1)
y_test = test["ProdTaken"]


# -----------------------------------
# Identify Columns
# -----------------------------------

categorical_columns = X_train.select_dtypes(
    exclude="number"
).columns


numerical_columns = X_train.select_dtypes(
    include="number"
).columns


# -----------------------------------
# Preprocessing Pipeline
# -----------------------------------

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numerical_columns),
        ("cat", categorical_pipeline, categorical_columns)
    ]
)


# -----------------------------------
# Model
# -----------------------------------

rf = RandomForestClassifier(
    random_state=42
)


# -----------------------------------
# Complete Pipeline
# -----------------------------------

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", rf)
    ]
)


# -----------------------------------
# Hyperparameter Tuning
# -----------------------------------

params = {

    "model__n_estimators":[100,200],

    "model__max_depth":[5,10,None],

    "model__min_samples_split":[2,5]

}


grid = GridSearchCV(
    pipeline,
    param_grid=params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)


grid.fit(
    X_train,
    y_train
)


# -----------------------------------
# Evaluation
# -----------------------------------

best_model = grid.best_estimator_


prediction = best_model.predict(X_test)


accuracy = accuracy_score(
    y_test,
    prediction
)

precision = precision_score(
    y_test,
    prediction
)

recall = recall_score(
    y_test,
    prediction
)

f1 = f1_score(
    y_test,
    prediction
)


print("All Tuned Parameter Combinations:")
cv_results = pd.DataFrame(grid.cv_results_)[
    ["params", "mean_test_score", "std_test_score", "rank_test_score"]
].sort_values("rank_test_score")
print(cv_results.to_string(index=False))

print("\nBest Parameters :", grid.best_params_)
print("Accuracy :", accuracy)
print("Precision :", precision)
print("Recall :", recall)
print("F1 Score :", f1)


# -----------------------------------
# Save Complete Pipeline and Metrics
# -----------------------------------

os.makedirs(
    "model",
    exist_ok=True
)


joblib.dump(
    best_model,
    "model/best_model.pkl"
)

with open("model/metrics.txt", "w") as f:
    f.write(f"Best Parameters : {grid.best_params_}\n")
    f.write(f"Accuracy : {accuracy}\n")
    f.write(f"Precision : {precision}\n")
    f.write(f"Recall : {recall}\n")
    f.write(f"F1 Score : {f1}\n")

print("Complete pipeline saved successfully")