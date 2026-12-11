import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================
# 1. LOAD DATASET
# =====================================

data = pd.read_csv("house_data.csv")

print("Dataset Loaded:", data.shape)

data = data.drop_duplicates()
data = data.dropna(subset=["price"])

features = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "age_years",
    "parking",
    "location"
]

X = data[features]
y = data["price"]

# =====================================
# 2. PREPROCESSING
# =====================================

numeric_features = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "age_years",
    "parking"
]

categorical_features = ["location"]

preprocessor = ColumnTransformer([
    (
        "num",
        SimpleImputer(strategy="median"),
        numeric_features
    ),
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]),
        categorical_features
    )
])

# =====================================
# 3. TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================
# 4. MACHINE LEARNING MODELS
# =====================================

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

results = []

best_model = None
best_score = -float("inf")
best_name = ""

# =====================================
# 5. MODEL TRAINING
# =====================================

for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    print("\nModel:", name)
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    if r2 > best_score:

        best_score = r2
        best_model = pipeline
        best_name = name

        best_predictions = predictions.copy()

# =====================================
# 6. FEATURE IMPORTANCE
# =====================================

final_model = best_model.named_steps["model"]

preprocessor = best_model.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()

if hasattr(final_model, "feature_importances_"):

    importance = final_model.feature_importances_

elif hasattr(final_model, "coef_"):

    importance = np.abs(final_model.coef_)

else:
    importance = None

if importance is not None:

    feature_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    feature_df = feature_df.sort_values(
        by="Importance",
        ascending=False
    )

    feature_df.to_csv(
        "feature_importance.csv",
        index=False
    )

    print("\nFeature Importance Saved!")

# =====================================
# 7. ACTUAL VS PREDICTED
# =====================================

prediction_df = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": best_predictions
})

prediction_df.to_csv(
    "prediction_results.csv",
    index=False
)

# =====================================
# 8. SAVE BEST MODEL
# =====================================

with open("house_price_model.pkl", "wb") as file:

    pickle.dump(best_model, file)

# =====================================
# 9. SAVE MODEL COMPARISON
# =====================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "model_comparison.csv",
    index=False
)

# =====================================
# 10. FINAL RESULT
# =====================================

print("\n================================")
print("ADVANCED MODEL TRAINING COMPLETE")
print("================================")

print("Best Model:", best_name)
print("Best R2 Score:", round(best_score, 4))

print("\nAll Files Saved Successfully!")
print("1. house_price_model.pkl")
print("2. model_comparison.csv")
print("3. feature_importance.csv")
print("4. prediction_results.csv")

print("================================")