import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import joblib

# ── 1. Load Data ──────────────────────────────────────────
df = pd.read_csv('data/AutoTrend.csv')

# ── 2. Map Trend to Bullish / Bearish ─────────────────────
trend_map = {
    0.0: 'Bullish',
    2.0: 'Bullish',
    4.0: 'Bullish',
    6.0: 'Bullish',
    1.0: 'Bearish',
    5.0: 'Bearish',
    7.0: 'Bearish',
    8.0: 'Bearish'
}

df['Trend'] = df['Trend'].map(trend_map)

# ── 3. Drop Neutral rows ──────────────────────────────────
df = df.dropna(subset=['Trend'])

# ── 4. Separate Features and Target ───────────────────────
X = df.drop(columns=['Trend'])
y = df['Trend'].map({'Bearish': 0, 'Bullish': 1})

# ── 5. Train / Test Split ─────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ── 6. Train XGBoost Model ────────────────────────────────
print("Training XGBoost model...")

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    eval_metric='logloss',
    random_state=42
)

model.fit(X_train, y_train)

# ── 7. Evaluate Model ─────────────────────────────────────
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ── 8. Save Model ─────────────────────────────────────────
joblib.dump(model, 'models/trend_model.pkl')
print("\nModel saved to models/trend_model.pkl")
print("\nStep 3 Complete.")
