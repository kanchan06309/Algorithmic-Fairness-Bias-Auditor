import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from src.auditor import AlgorithmicAuditor
from src.mitigator import BiasMitigationEngine

# 1. Generate Synthetic Medical Insurance Data to simulate our environment
np.random.seed(42)
n_samples = 1000
data = {
    'age': np.random.randint(18, 65, n_samples),
    'bmi': np.random.uniform(18.5, 40.0, n_samples),
    'children': np.random.randint(0, 5, n_samples),
    'region': np.random.choice(['North', 'South', 'East', 'West'], n_samples),
    'charges': np.random.uniform(5000, 45000, n_samples)
}
df = pd.DataFrame(data)

# Force a synthetic bias: Artificially inflate actual charges for the 'South' region
df.loc[df['region'] == 'South', 'charges'] += 12000

# Encode categorical values for baseline training
df_encoded = pd.get_dummies(df, columns=['region'], drop_first=False)

# 2. Train-Test Split
X = df_encoded.drop(columns=['charges'])
y = df_encoded['charges']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preserve the unencoded string column for clear demographic group auditing
X_test_meta = df.loc[X_test.index]

# 3. Train Baseline Biased Model
baseline_model = GradientBoostingRegressor(random_state=42)
baseline_model.fit(X_train, y_train)
baseline_preds = baseline_model.predict(X_test)

print("=== RUNNING ALGORITHMIC BIAS AUDIT (SENSITIVE FEATURE: REGION) ===")
auditor = AlgorithmicAuditor(X_test_meta, y_test, baseline_preds, 'region')
baseline_metrics, baseline_disparity = auditor.compute_bias_metrics()
print(baseline_metrics)
print(f"\nBaseline Group Error Disparity (MAE Max Difference): {baseline_disparity:.2f} USD")

# 4. Trigger Bias Mitigation Framework
print("\n=== INITIALIZING SAMPLE-WEIGHT MITIGATION ENGINE ===")
# Re-map target region back onto training dataframe for weight computations
X_train_meta = df.loc[X_train.index]
mitigator = BiasMitigationEngine(X_train_meta, y_train, 'region')

fair_model = mitigator.train_fair_model()
X_test_clean = X_test.copy() # Ensure features stay aligned
fair_preds = fair_model.predict(X_test_clean)

# 5. Re-Audit the Mitigated Model
fair_auditor = AlgorithmicAuditor(X_test_meta, y_test, fair_preds, 'region')
fair_metrics, fair_disparity = fair_auditor.compute_bias_metrics()

print("\n=== POST-MITIGATION AUDIT RESULTS ===")
print(fair_metrics)
print(f"\nMitigated Group Error Disparity (MAE Max Difference): {fair_disparity:.2f} USD")