import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from math import sqrt


data = pd.read_csv("Pokemon.csv")


data = data.drop(columns=["#", "Name"])


data["Total_cat"] = pd.cut(data["Total"],
                           bins=[0, 150, 300, 450, 600, np.inf],
                           labels=[1, 2, 3, 4, 5])
data['Legendary'] = data['Legendary'].astype(int)

split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(data, data["Total_cat"]):
    strat_train_set = data.loc[train_index]
    strat_test_set = data.loc[test_index]

strat_train_set = strat_train_set.drop(columns=["Total_cat"])
strat_test_set = strat_test_set.drop(columns=["Total_cat"])


x_features = strat_train_set.drop(["Speed", "Total"], axis=1)  # remove target & leakage
y_labels = strat_train_set["Speed"].copy()

x_test = strat_test_set.drop(["Speed", "Total"], axis=1)
y_test = strat_test_set["Speed"].copy()


num_attribs = x_features.select_dtypes(include=[np.number]).columns.tolist()
cat_attribs = x_features.select_dtypes(exclude=[np.number]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_attribs),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_attribs)
])


lin_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

tree_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", DecisionTreeRegressor(random_state=42))
])

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(random_state=42))
])


def rmse_cv(model, X, y):
    scores = cross_val_score(model, X, y,
                             scoring="neg_mean_squared_error", cv=5)
    rmse_scores = np.sqrt(-scores)
    return rmse_scores.mean(), rmse_scores.std()

lin_rmse, lin_std = rmse_cv(lin_pipeline, x_features, y_labels)
tree_rmse, tree_std = rmse_cv(tree_pipeline, x_features, y_labels)
rf_rmse, rf_std = rmse_cv(rf_pipeline, x_features, y_labels)

print("Linear Regression RMSE:", lin_rmse, "+/-", lin_std)
print("Decision Tree RMSE:", tree_rmse, "+/-", tree_std)
print("Random Forest RMSE:", rf_rmse, "+/-", rf_std)


final_model = rf_pipeline.fit(x_features, y_labels)
final_predictions = final_model.predict(x_test)

final_mse = mean_squared_error(y_test, final_predictions)
final_rmse = sqrt(final_mse)

print("\nFinal Random Forest Test RMSE:", final_rmse)


results_df = strat_test_set.copy()
results_df["Predicted_Speed"] = final_predictions
results_df["Error"] = results_df["Predicted_Speed"] - results_df["Speed"]

results_df.to_csv("pokemon_speed_predictions.csv", index=False)
print("\nPredictions saved to pokemon_speed_predictions.csv")
