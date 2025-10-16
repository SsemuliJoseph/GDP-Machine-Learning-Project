import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# --- 1. Load/Re-create the Prepared Data from data_prep.py ---

# Since this file runs independently, we recreate the prepared data structure.
gdp_data = {
    'Country': ['Uganda', 'Kenya', 'Tanzania', 'Rwanda', 'Burundi', 'Nigeria', 'South Africa', 'Egypt', 'Mauritius', 'Ethiopia', 'Zambia'],
    'GDP_Per_Capita': [2500, 5800, 3100, 2300, 800, 6000, 15000, 14000, 25000, 2900, 3500]
}
ls_data = {
    'Country': ['Uganda', 'Kenya', 'Tanzania', 'Rwanda', 'Burundi', 'Nigeria', 'South Africa', 'Egypt', 'Mauritius', 'Ethiopia', 'Zambia'],
    'Life_Satisfaction': [4.5, 5.1, 4.3, 3.9, 3.2, 5.5, 6.1, 4.8, 7.0, 4.0, 4.2]
}
data = pd.merge(pd.DataFrame(gdp_data), pd.DataFrame(ls_data), on='Country', how='inner').dropna()
data['Log_GDP_Per_Capita'] = np.log(data['GDP_Per_Capita'])

X = data[['Log_GDP_Per_Capita']] # Feature
y = data['Life_Satisfaction']  # Target
countries = data['Country'] # Keep track of country names

# --- 2. Data Splitting (Phase 4, Step 4.1) ---

# Concept Explanation: train_test_split
# We split the data into training and testing sets.
# Training set: Used to teach the model the relationship between X and y. (80% of data)
# Testing set: Kept separate and unseen by the model until the very end. Used to evaluate
#              how well the model generalizes to new, unseen data. (20% of data)
X_train, X_test, y_train, y_test, countries_train, countries_test = train_test_split(
    X, y, countries, test_size=0.2, random_state=42
)

print("--- Data Split Summary ---")
print(f"Total samples: {len(X)}")
print(f"Training samples (80%): {len(X_train)}")
print(f"Testing samples (20%): {len(X_test)}")

# --- 3. Model Training (Phase 4, Step 4.2 & 4.3) ---

# Concept Explanation: KNeighborsRegressor
# This imports the k-NN algorithm specifically for regression (predicting a number, not a class).
# We set k=3 (n_neighbors=3) as a starting point, matching the original example.
k = 3
knn_reg = KNeighborsRegressor(n_neighbors=k)

# Fit the model: This is where the model 'learns' the data patterns.
# For k-NN, 'fitting' simply means storing the training data.
knn_reg.fit(X_train, y_train)

# --- 4. Prediction and Evaluation (Phase 5, Step 5.1 & 5.2) ---

# Predict the Life Satisfaction for the unseen test data
y_pred = knn_reg.predict(X_test)

# Calculate Evaluation Metrics
# Concept Explanation: Mean Squared Error (MSE) and R-squared (R2)
# MSE: Measures the average squared difference between the actual value and the predicted value. Lower is better.
mse = mean_squared_error(y_test, y_pred)
# R2: Represents the proportion of the variance for a dependent variable that's explained by the independent variable. Closer to 1.0 is better.
r2 = r2_score(y_test, y_pred)


print("\n--- Model Evaluation (k=3) ---")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared Score (R2): {r2:.4f}")

# --- 5. Predicting a New Country (Example: Predicting Life Satisfaction for a hypothetical new country) ---

# Let's predict for a hypothetical African country with a GDP of $4,500 (Log GDP is np.log(4500) = 8.4118)
hypothetical_gdp = 4500
hypothetical_log_gdp = np.log(hypothetical_gdp)

# The model expects the feature to be in the same format: a DataFrame with a column named 'Log_GDP_Per_Capita'
new_data_point = pd.DataFrame({'Log_GDP_Per_Capita': [hypothetical_log_gdp]})
predicted_ls = knn_reg.predict(new_data_point)

print(f"\n--- Prediction Example ---")
print(f"Hypothetical Country GDP: ${hypothetical_gdp:,.0f}")
print(f"Predicted Life Satisfaction (k={k}): {predicted_ls[0]:.2f}")
