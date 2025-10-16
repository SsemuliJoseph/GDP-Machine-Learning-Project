import pandas as pd
import numpy as np

# --- 1. Simulate Data Acquisition (In a real project, you would load CSVs here) ---

# Hypothetical GDP per Capita Data (in 1000s PPP International $)
gdp_data = {
    'Country': ['Uganda', 'Kenya', 'Tanzania', 'Rwanda', 'Burundi', 'Nigeria', 'South Africa', 'Egypt', 'Mauritius', 'Ethiopia', 'Zambia'],
    'GDP_Per_Capita': [2500, 5800, 3100, 2300, 800, 6000, 15000, 14000, 25000, 2900, 3500]
}
df_gdp = pd.DataFrame(gdp_data)

# Hypothetical Life Satisfaction Data (0-10 scale)
ls_data = {
    'Country': ['Uganda', 'Kenya', 'Tanzania', 'Rwanda', 'Burundi', 'Nigeria', 'South Africa', 'Egypt', 'Mauritius', 'Ethiopia', 'Zambia'],
    'Life_Satisfaction': [4.5, 5.1, 4.3, 3.9, 3.2, 5.5, 6.1, 4.8, 7.0, 4.0, 4.2]
}
df_ls = pd.DataFrame(ls_data)

# Introducing a missing value for demonstration
df_ls.loc[df_ls['Country'] == 'Burundi', 'Life_Satisfaction'] = np.nan

# --- 2. Data Merging and Cleaning (Phase 2, Step 2.1 & 2.2) ---

# Merge the two datasets on the 'Country' column
data = pd.merge(df_gdp, df_ls, on='Country', how='inner')

# Handle Missing Data: Drop rows with any missing values
data_cleaned = data.dropna()

# --- 3. Feature Engineering: Log Transformation (Phase 2, Step 2.3) ---

# Apply log transformation to the GDP feature
data_cleaned['Log_GDP_Per_Capita'] = np.log(data_cleaned['GDP_Per_Capita'])

# --- 4. Final Data Preparation (Phase 2, Step 2.4) ---

# Define Features (X) and Target (y)
X = data_cleaned[['Log_GDP_Per_Capita']] # Feature: Must be a DataFrame (double brackets)
y = data_cleaned['Life_Satisfaction']  # Target: A Series

print("--- Initial Data Snapshot ---")
print(data)
print("\n--- Final Prepared Data Snapshot (Ready for Modeling) ---")
print(data_cleaned)
print("\nShape of Feature Data (X):", X.shape)
print("Shape of Target Data (y):", y.shape)
