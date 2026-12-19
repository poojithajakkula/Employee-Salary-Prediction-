# -*- coding: utf-8 -*-


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

"""** 1. Load dataset**"""

df=pd.read_csv("/content/employee_salary.csv")

df.shape

df.head()

df.info()

df.isnull().sum()

df.describe()

df.duplicated().sum()

df.dtypes

"""**2. Basic cleaning**"""

df = df.drop_duplicates().copy()

df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")

df = df.dropna(subset=["Salary"])
df = df[df["Salary"] > 0]

"""**3. Exploratory Data Analysis**"""

df.describe(include="all")

plt.figure(figsize=(8, 5))
sns.histplot(df["Salary"], kde=True)
plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Years_Experience", y="Salary", hue="Education")
plt.title("Salary vs Years of Experience")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x="Job_Title", y="Salary")
plt.title("Salary Distribution by Job Title")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.show()

"""**4. Define features and target**"""

target = "Salary"
X = df.drop(columns=[target])
y = df[target]

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()

categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

"""**5. Preprocessing**:

impute missing values, scale numeric data, and one-hot encode categorical data.
"""

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

"""# 6. Train-test split

"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

"""# 7. Train and compare regression models"""

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=250, max_depth=12, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42)
}

results = []
trained_pipelines = {}

for name, model in models.items():
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2_Score": r2
    })

trained_pipelines[name] = pipeline

results_df = pd.DataFrame(results).sort_values("RMSE")
print("\nModel comparison:\n", results_df)

"""# 8. Select best model based on lowest test RMSE"""

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_pipelines[best_model_name]
print("\nBest model based on test RMSE:", best_model_name)

"""# 9. Actual vs predicted plot"""

best_predictions = best_model.predict(X_test)
plt.figure(figsize=(7, 6))
sns.scatterplot(x=y_test, y=best_predictions)
min_val = min(y_test.min(), best_predictions.min())
max_val = max(y_test.max(), best_predictions.max())
plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title(f"Actual vs Predicted Salary - {best_model_name}")
plt.tight_layout()
plt.show()

"""# 10. Predict salary for a new example.
 Keep feature names and categories consistent with the training data.
"""

new_employee = pd.DataFrame([{
    "Age": 27,
    "Years_Experience": 4,
    "Education": "Bachelor's",
    "Job_Title": "Data Analyst",
    "Location": "Hyderabad",
    "Company_Size": "Medium"
}])

predicted_salary = best_model.predict(new_employee)[0]
print(f"\nEstimated salary for sample employee: ₹{predicted_salary:,.0f}")

"""
# 11. Save model comparison table"""

results_df.to_csv("model_comparison_results.csv", index=False)
print("\nSaved model_comparison_results.csv")
