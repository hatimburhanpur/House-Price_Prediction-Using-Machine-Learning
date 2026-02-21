# key points:
# 1)Linear Regression:  use StandardScaler to scale your features before training.
# 2)Random Forest:  does NOT require scaling, works fine on raw numbers.

# -------------------------------------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# Load dataset
data = pd.read_csv(r"C:\Users\User\OneDrive\Desktop\Datascience + ML\House price prediction\archive\data.csv")

# Drop unnecessary columns
data = data.drop(['street', 'statezip', 'country', 'date'], axis=1)

# One-hot encode 'city'
data = pd.get_dummies(data, drop_first=True)

# Features and target
x = data.drop('price', axis=1)
y = data['price']

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Feature scaling for Linear Regression
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# Linear Regression
lr_model = LinearRegression()
lr_model.fit(x_train_scaled, y_train)
lr_pred = lr_model.predict(x_test_scaled)

print("===== Linear Regression Metrics =====")
print("MAE:", mean_absolute_error(y_test, lr_pred))
print("MSE:", mean_squared_error(y_test, lr_pred))
print("R2 Score:", r2_score(y_test, lr_pred))

# Random Forest Regression
rd_model = RandomForestRegressor(n_estimators=100, random_state=42)
rd_model.fit(x_train, y_train)
rd_predc = rd_model.predict(x_test)

print("\n===== Random Forest Metrics =====")
print("MAE:", mean_absolute_error(y_test, rd_predc))
print("MSE:", mean_squared_error(y_test, rd_predc))
print("R2 Score:", r2_score(y_test, rd_predc))

# Compare models
model = ['Linear Regression', 'Random Forest']
r2_scores = [r2_score(y_test, lr_pred), r2_score(y_test, rd_predc)]

plt.bar(model, r2_scores, color=["skyblue", 'orange'])
plt.xlabel("Model")
plt.ylabel("R2 Score")
plt.title("Comparison of Linear Regression and Random Forest")
plt.tight_layout()
plt.show()

# New house prediction
new_house_df = pd.DataFrame(np.zeros((1, x.shape[1])), columns=x.columns)

# Fill numeric features
new_house_df['sqft_living'] = 2000
new_house_df['bedrooms'] = 3
new_house_df['bathrooms'] = 2

# Fill a valid city column automatically
city_cols = [col for col in x.columns if 'city' in col]
if city_cols:
    new_house_df[city_cols[0]] = 1

# Random Forest Prediction
rf_price = rd_model.predict(new_house_df)
print("Random Forest Regression:", rf_price[0])

# Linear Regression Prediction
new_house_scaled = scaler.transform(new_house_df)
lr_price = lr_model.predict(new_house_scaled)
print("Linear Regression:", lr_price[0])