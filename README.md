# Bitcoin Price Analysis & Prediction

Analysis of Bitcoin price data over the last 12 months, including
a machine learning model that predicts next day price direction.

## Findings
- Average price: $95,830
- All time high: $124,752 (July 14, 2025)
- Best month: April 2026 (+11%)
- Worst month: November 2025 (-17%)
- Highest volume day: July 14, 2025 — driven by institutional ETF inflows
- ML model test accuracy: 44% (crypto is notoriously hard to predict)

## ML Model
- Algorithm: Logistic Regression
- Training data: 2 years of daily BTC-USD prices
- Features: moving averages, momentum, volatility, volume change
- Overfitting detection: training vs testing accuracy comparison

## How to run
```bash
pip install pandas matplotlib yfinance scikit-learn
python analysis.py   
python predict.py     
```

## Tech used
- Python, Pandas, Matplotlib, yfinance, scikit-learn

## Charts

### Price History
![Bitcoin Price](bitcoin_chart.png)

### Monthly Returns
![Monthly Returns](bitcoin_monthly.png)