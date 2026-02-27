import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor
import joblib

# ── 1. Load Data ──────────────────────────────────────────
df = pd.read_csv('data/OHLCRS.csv')

# ── 2. Define Features and Targets ───────────────────────
target_cols = ['R1', 'R2', 'R3', 'S1', 'S2', 'S3']

X = df.drop(columns=target_cols)
y = df[target_cols]

print("Features shape:", X.shape)
print("Targets shape:", y.shape)

# ── 3. Train / Test Split ─────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining set size:", X_train.shape)
print("Testing set size:", X_test.shape)

# ── 4. Train MultiOutput XGBoost Regressor ────────────────
print("\nTraining Support/Resistance model...")

model = MultiOutputRegressor(
    XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        eval_metric='rmse',
        random_state=42
    )
)

model.fit(X_train, y_train)

# ── 5. Evaluate Model ─────────────────────────────────────
y_pred = model.predict(X_test)

print("\nResults per target:")
for i, col in enumerate(target_cols):
    mae = mean_absolute_error(y_test[col], y_pred[:, i])
    r2 = r2_score(y_test[col], y_pred[:, i])
    print(f"  {col} → MAE: {mae:.2f}  R2: {r2:.4f}")

# ── 6. Save Model ─────────────────────────────────────────
joblib.dump(model, 'models/sr_model.pkl')
print("\nModel saved to models/sr_model.pkl")
print("\nStep 4 Complete.")