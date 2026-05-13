import yfinance as yf
import pandas as pd
import numpy as np

#  scikit learn things
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# fetch 2 years for more training data
print("Fetching Bitcoin data 0f the last 2 years...")
btc = yf.download("BTC-USD", period="2y")
btc.columns = btc.columns.get_level_values(0)

# create features
print("Creating features...")
btc["MA7"] = btc["Close"].rolling(7).mean()
btc["MA30"] = btc["Close"].rolling(30).mean()
btc["Momentum"] = btc["Close"].pct_change()
btc["Volatility"] = btc["High"] - btc["Low"]
btc["Volume_Change"] = btc["Volume"].pct_change()

# create label — 1 if tomorrow is higher, 0 if lower
btc["Tomorrow"] = btc["Close"].shift(-1)
btc["Target"] = (btc["Tomorrow"] > btc["Close"]).astype(int)


btc["MA7_MA30_ratio"] = btc["MA7"] / btc["MA30"]
btc["Price_Position"] = (btc["Close"] - btc["Low"]) / (btc["High"] - btc["Low"])
btc["3day_momentum"] = btc["Close"].pct_change(3)
btc["7day_momentum"] = btc["Close"].pct_change(7)

# drop rows with NaN (important)
btc = btc.dropna()

# define features and label
features = [
    "Close",
    "Volume",
    "MA7",
    "MA30",
    "Momentum",
    "Volatility",
    "Volume_Change",
    "MA7_MA30_ratio",
    "Price_Position",
    "3day_momentum",
    "7day_momentum",
]
X = btc[features]
y = btc["Target"]

# random splitting was a bad idea so spliting this way
split_index = int(len(btc) * 0.8)
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print(f"Training on {len(X_train)} days")
print(f"Testing on {len(X_test)} days")

# scaling first for logistic regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# training logistic regression
print("\nTraining the model....")
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# test
predictions = model.predict(X_test_scaled)
train_predictions = model.predict(X_train_scaled)

train_accuracy = accuracy_score(y_train, train_predictions)
test_accuracy = accuracy_score(y_test, predictions)

print(f"Training accuracy: {train_accuracy:.2%}")
print(f"Testing accuracy:  {test_accuracy:.2%}")
print(f"Difference: {(train_accuracy - test_accuracy):.2%}")


# predict tomorrow
latest = btc[features].iloc[-1:]
latest_scaled = scaler.transform(latest)
prediction = model.predict(latest_scaled)[0]
confidence = model.predict_proba(latest_scaled)[0][prediction]
print(f"\nTomorrow's prediction: {'UP 📈' if prediction == 1 else 'DOWN 📉'}")
print(f"Confidence: {confidence:.2%}")
