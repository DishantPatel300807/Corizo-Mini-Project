"""Simple Stock Price Prediction using Linear Regression (Infosys dataset)."""

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def main():
    # 1. Load the dataset
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "infy_stock.csv")
    df = pd.read_csv(csv_path)

    # Clean missing rows and sort by date (oldest -> newest)
    df = df.dropna().copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df = df.sort_values("Date").reset_index(drop=True)

    # Predict next day's Close price (or Open price if Close is not in the file)
    price_col = "Close" if "Close" in df.columns else "Open"

    # 2. Create simple features
    df["MA_5"] = df[price_col].rolling(window=5).mean()
    df["MA_10"] = df[price_col].rolling(window=10).mean()
    df["Target"] = df[price_col].shift(-1)  # Next trading day's price

    feature_cols = ["Open", "High", "Low", "Volume", "MA_5", "MA_10"]

    # Save the latest row to forecast the next trading day at the end
    latest_row = df.iloc[[-1]]
    model_df = df.dropna().reset_index(drop=True)

    X = model_df[feature_cols]
    y = model_df["Target"]
    dates = model_df["Date"]

    # 3. Split into training (80%) and testing (20%) sets in time order
    split_index = int(len(model_df) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    test_dates = dates.iloc[split_index:]

    # 4. Train a simple Linear Regression model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 5. Predict and evaluate
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print("=== Infosys Stock Price Prediction ===")
    print(f"Total rows used : {len(model_df)}")
    print(f"Date range      : {dates.iloc[0].date()} to {dates.iloc[-1].date()}")
    print(f"Target column   : Next-day {price_col}")
    print(f"MAE             : {mae:.2f}")
    print(f"RMSE            : {rmse:.2f}")
    print(f"R2 Score        : {r2:.4f}")

    # Show a few actual vs predicted values
    comparison = pd.DataFrame({
        "Date": test_dates.dt.strftime("%Y-%m-%d").values,
        "Actual": y_test.values,
        "Predicted": predictions.round(2),
    })
    print("\nLast 5 Test Predictions:")
    print(comparison.tail(5).to_string(index=False))

    # Predict the next trading day after the last available date
    next_day_pred = model.predict(latest_row[feature_cols])[0]
    last_date = latest_row["Date"].iloc[0].strftime("%Y-%m-%d")
    print(f"\nPredicted {price_col} for the trading day after {last_date}: {next_day_pred:.2f}")

    # 6. Plot actual vs predicted stock prices
    plt.figure(figsize=(10, 5))
    plt.plot(test_dates, y_test.values, label="Actual Price", color="blue")
    plt.plot(test_dates, predictions, label="Predicted Price", color="orange", linestyle="--")
    plt.title(f"Infosys Stock Price Prediction (Next-Day {price_col})")
    plt.xlabel("Date")
    plt.ylabel("Price (INR)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = os.path.join(base_dir, "stock_prediction_plot.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Saved plot to: {plot_path}")
    plt.show()


if __name__ == "__main__":
    main()
