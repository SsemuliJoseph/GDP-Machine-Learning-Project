import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# --- 1. Load/Re-create the Prepared Data and Model (Setup) ---

# Recreate the data preparation steps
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
countries = data['Country'] # Country names

# Split and Train the Model (as before)
X_train, X_test, y_train, y_test, countries_train, countries_test = train_test_split(
    X, y, countries, test_size=0.2, random_state=42
)

k = 3
knn_reg = KNeighborsRegressor(n_neighbors=k)
knn_reg.fit(X_train, y_train)
y_pred = knn_reg.predict(X_test)

# --- 2. Full Prediction for Plotting ---

# To plot the best fit line, we need predictions across the entire range of X (Log GDP).
# We use the full dataset for prediction, not just the test set.
y_full_pred = knn_reg.predict(X)

# --- 3. Visualization with Matplotlib (Phase 5, Step 5.3) ---

# Concept: The plot shows the relationship and the model's prediction line.
plt.figure(figsize=(10, 6))

# Plot the Actual Data Points (Scatter Plot)
plt.scatter(X['Log_GDP_Per_Capita'], y, color='#4CAF50', label='Actual Country Data', s=100)

# Plot the Model's Predicted Line (This is how the model 'sees' the relationship)
# We sort the data before plotting the line to ensure it is smooth.
sort_idx = np.argsort(X['Log_GDP_Per_Capita'].values)
plt.plot(X['Log_GDP_Per_Capita'].values[sort_idx], y_full_pred[sort_idx],
         color='#2196F3', linestyle='--', label=f'k-NN Prediction Line (k={k})', linewidth=2)

# Label data points (optional but highly informative)
for i, country in enumerate(countries):
    # Adjust position slightly for better visibility
    plt.annotate(country, (X.iloc[i]['Log_GDP_Per_Capita'] + 0.05, y.iloc[i] - 0.03), fontsize=9)

plt.title('Relationship between Log GDP and Life Satisfaction (k-NN Regression)')
plt.xlabel('Log of GDP Per Capita (Indicator of Wealth)')
plt.ylabel('Life Satisfaction Score (0-10)')
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.show() # 

# --- 4. Residual Analysis (Phase 5, Step 5.4) ---

# Concept: Residuals
# Residual = Actual Value (y) - Predicted Value (y_full_pred)
# Positive Residual: Country is happier than expected based on its GDP.
# Negative Residual: Country is less happy than expected based on its GDP.

residuals = y - y_full_pred

# Create a DataFrame to analyze the results
results = pd.DataFrame({
    'Country': countries,
    'Log_GDP': X['Log_GDP_Per_Capita'],
    'Actual_LS': y,
    'Predicted_LS': y_full_pred,
    'Residual': residuals.round(4)
}).sort_values(by='Residual', ascending=False) # Sort by residual to find the biggest outliers

print("\n--- Residual Analysis (Countries performing better/worse than expected) ---")
print("Positive Residual = Happier than expected (Stronger Social/Health factors)")
print("Negative Residual = Less happy than expected (Weaker Social/Health factors)")
print(results)
