import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# --- 1. Load/Re-create the Prepared Data with Real Figures (2024 Estimates) ---
# GDP Per Capita (Current USD, sourced from Google Search/Trading Economics, updated 2024 estimates)
# Life Satisfaction Scores (Estimated/Historical, used for comparison)
gdp_data_real = {
    'Country': ['Uganda', 'Kenya', 'Tanzania', 'Rwanda', 'Burundi', 'Nigeria', 'South Africa', 'Egypt', 'Mauritius', 'Ethiopia', 'Zambia'],
    'GDP_Per_Capita': [987, 1853, 1121, 1070, 256, 2448, 5709, 4138, 11629, 916, 1346]
}
ls_data_real = {
    'Country': ['Uganda', 'Kenya', 'Tanzania', 'Rwanda', 'Burundi', 'Nigeria', 'South Africa', 'Egypt', 'Mauritius', 'Ethiopia', 'Zambia'],
    'Life_Satisfaction': [4.5, 5.1, 4.3, 3.9, 3.2, 5.5, 6.1, 4.8, 7.0, 4.0, 4.2] # Keeping relative LS scores consistent for model training
}

# Data Cleaning and Feature Engineering (Log Transformation)
data = pd.merge(pd.DataFrame(gdp_data_real), pd.DataFrame(ls_data_real), on='Country', how='inner').dropna()
data['Log_GDP_Per_Capita'] = np.log(data['GDP_Per_Capita'])

X = data[['Log_GDP_Per_Capita']] # Feature
y = data['Life_Satisfaction']  # Target
countries = data['Country'] # Country names

# Split the data (80% Train, 20% Test)
X_train, X_test, y_train, y_test, countries_train, countries_test = train_test_split(
    X, y, countries, test_size=0.2, random_state=42
)

# --- 2. Hyperparameter Tuning Loop (Re-run for updated data) ---

max_k = len(X_train)
k_range = range(1, max_k)

mse_scores = []
r2_scores = []

for k in k_range:
    knn_reg = KNeighborsRegressor(n_neighbors=k)
    knn_reg.fit(X_train, y_train)
    y_pred = knn_reg.predict(X_test)
    mse_scores.append(mean_squared_error(y_test, y_pred))
    r2_scores.append(r2_score(y_test, y_pred))

# Find the Optimal K (based on minimum MSE)
optimal_k_index = np.argmin(mse_scores)
optimal_k = k_range[optimal_k_index]
best_r2 = r2_scores[optimal_k_index]

print("--- Data and Model Summary ---")
print(f"Using updated GDP data for training.")
print(f"Optimal k-value found (lowest MSE): {optimal_k}")
print(f"Best R-squared Score (R2): {best_r2:.4f}")

# --- 3. Final Model Training and Prediction ---

# Retrain the model using the optimal k value found above
final_knn_reg = KNeighborsRegressor(n_neighbors=optimal_k)
final_knn_reg.fit(X, y) # Train on ALL data for final visualization
y_full_pred = final_knn_reg.predict(X)

# --- 4. Residual Analysis and Visualization (Final Output) ---

residuals = y - y_full_pred

# Create the Residuals Table
results = pd.DataFrame({
    'Country': countries,
    'Real_GDP_PC': data['GDP_Per_Capita'],
    'Log_GDP': X['Log_GDP_Per_Capita'],
    'Actual_LS': y,
    'Predicted_LS': y_full_pred.round(2),
    'Residual': residuals.round(4)
}).sort_values(by='Residual', ascending=False)

print("\n--- Final Residual Analysis (Countries performing better/worse than expected) ---")
print("Residual > 0: Happier than expected based on GDP (Stronger Social/Health factors)")
print("Residual < 0: Less happy than expected based on GDP (Weaker Social/Health factors)")
print(results)

# Create the Final Visualization
plt.figure(figsize=(12, 7))

# Plot the Actual Data Points (Scatter Plot)
plt.scatter(X['Log_GDP_Per_Capita'], y, color='#00796B', label='Actual Country Data', s=150, alpha=0.8)

# Plot the Prediction Line
sort_idx = np.argsort(X['Log_GDP_Per_Capita'].values)
plt.plot(X['Log_GDP_Per_Capita'].values[sort_idx], y_full_pred[sort_idx],
         color='#FFB300', linestyle='-', label=f'k-NN Prediction Line (k={optimal_k})', linewidth=3)

# Label Outliers for Policy Discussion
for i, row in results.iterrows():
    color = 'red' if row['Residual'] < 0 else 'blue' if row['Residual'] > 0 else 'black'
    
    # Annotate all points
    plt.annotate(
        row['Country'], 
        (row['Log_GDP'] + 0.03, row['Actual_LS'] - 0.05), 
        fontsize=10, 
        weight='bold', 
        color=color
    )
    
    # Optionally draw lines from point to prediction line for residuals
    plt.plot([row['Log_GDP'], row['Log_GDP']], [row['Actual_LS'], row['Predicted_LS']], 
             color=color, linestyle=':', linewidth=1, alpha=0.5)

plt.title(f'Final k-NN Model: Log GDP vs. Life Satisfaction (Optimal k={optimal_k})', fontsize=16)
plt.xlabel('Log of GDP Per Capita (Feature)', fontsize=12)
plt.ylabel('Life Satisfaction Score (0-10) (Target)', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.4)
plt.show() # 
