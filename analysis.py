import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

# lets fetch only 1 year worth of data using yfinance

btc = yf.download("BTC-USD", period="1y")

# to look at the data
print("Shape:", btc.shape)
print("\nFirst 5 rows:")
print(btc.head())
print("\nLast 5 rows:")
print(btc.tail())
print("\nBasic stats:")
print(btc.describe())


# plot closing price
print("Plotting the chart!!!")
plt.figure(figsize=(12, 6))
plt.plot(btc.index, btc["Close"], color="orange", linewidth=1.5)
plt.title("Bitcoin Price - Last 1 Year")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("bitcoin_chart.png")
print("Chart saved as bitcoin_chart.png")

# max volume and price
max_vol_date = btc["Volume"].idxmax()
print(f"\nHighest volume day: {max_vol_date}")
print(f"Price that day: ${btc.loc[max_vol_date]['Close']:,.2f}")
print(f"Volume: {btc.loc[max_vol_date]['Volume']:,.0f}")

# flattened the column names first to get better chart
btc.columns = btc.columns.get_level_values(0)

# add a month column
btc["Month"] = btc.index.get_level_values("Date").strftime("%Y-%m")


# now resample
monthly = btc["Close"].resample("ME").last()
monthly_returns = monthly.pct_change() * 100


# convert index to string for clean bar chart
monthly_returns.index = monthly_returns.index.strftime("%Y-%m")


print("Now Plotting the monthly return percentage !!!")
plt.figure(figsize=(12, 6))
monthly_returns = monthly_returns.dropna().astype(float)
colors = ["green" if x > 0 else "red" for x in monthly_returns]
plt.bar(monthly_returns.index, monthly_returns, color=colors, alpha=0.7)
plt.title("Bitcoin Monthly Returns (%)")
plt.xlabel("Month")
plt.ylabel("Return (%)")
plt.axhline(y=0, color="black", linewidth=0.5)
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("bitcoin_monthly.png")
print("Saved bitcoin_monthly.png")

# find best and worst month
best_month = monthly_returns.idxmax()
worst_month = monthly_returns.idxmin()

# printing best and worst month
print("Final Stat:")
print(f"Best month: {best_month} → {monthly_returns[best_month]:.2f}%")
print(f"Worst month: {worst_month} → {monthly_returns[worst_month]:.2f}%")
