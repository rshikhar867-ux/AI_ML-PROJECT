import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
# Get today's date from user input
date = input("Enter today's date (YYYY-MM-DD): ")
tick = input("Enter ticket symbol ")
# Download stock data
ticker = tick # You can change this to any stock ticker
data = yf.download(ticker, start='2020-01-01'
, end=date)
# Feature engineering
data['EMA12'] = data['Close'].ewm(span=12,
adjust=False).mean()
data['EMA26'] = data['Close'].ewm(span=26,
adjust=False).mean()
data['MACD'] = data['EMA12'] - data['EMA26']
data['Signal_Line'] = data['MACD'].ewm(span=9,
adjust=False).mean()
data['RSI'] = 100 - (100 / (1 +
data['Close'].pct_change().rolling(window=14).mean() /
data['Close'].pct_change().rolling(window=14).std()))
data['Target'] = 0
data.loc[data['MACD'] > data['Signal_Line'], 'Target'] = 1
data.loc[data['MACD'] < data['Signal_Line'], 'Target'] = -1
data = data.dropna()
# Features and target
features = ['EMA12', 'EMA26', 'MACD', 'Signal_Line', 'RSI']
X = data[features]
y = data['Target']
# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y,
test_size=0.2, random_state=42)
# Train the model
model = RandomForestClassifier(n_estimators=200,
max_depth=10, random_state=42)
model.fit(X_train, y_train)
# Make predictions
y_pred = model.predict(X_test)
# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy * 100:.2f}%')
# Predict for tomorrow
tomorrow_features = X.iloc[-1].values.reshape(1,
-1)
tomorrow_prediction = model.predict(tomorrow_features)
action = 'Buy' if tomorrow_prediction == 1 else 'Sell' if
tomorrow_prediction == -1 else 'Hold'
print(f'Tomorrow\'s action: {action}')