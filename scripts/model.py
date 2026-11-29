import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

tf.keras.utils.set_random_seed(42) # NNs start with random weights

df = pd.read_csv("data/H17K-1_0.2m_daily.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Extract temperature values
temperatures = df["temp_c"].values.reshape(-1, 1)

### Create Training splits
# 70/15/15 train/val/test split
n = len(temperatures)
train_end = int(n * 0.70)
val_end   = int(n * 0.85)

train_raw = temperatures[:train_end]
val_raw   = temperatures[train_end:val_end]
test_raw  = temperatures[val_end:]

# Scale the data (NNs train better on data with values close to 0)
scaler = StandardScaler()
scaler.fit(train_raw)
# scaler was fit on train_raw only; now apply it to the full series
scaled = scaler.transform(temperatures)

train = scaler.transform(train_raw)
val   = scaler.transform(val_raw)
test  = scaler.transform(test_raw)

# Forecasting parameters
lookback = 30 # ~1-month look back
horizon = 14 # forecast two weeks 

# Windowing function (make examples so the CNN can learn)
def make_windows(series, lookback, horizon, start, end):
    # Targets fall in [start, end). Inputs may reach back before start.
    X, y = [], []
    for i in range(start, end - horizon + 1):
        X.append(series[i - lookback : i])      # 60 days before i
        y.append(series[i : i + horizon])       # 14 days starting at i
    return np.array(X), np.array(y)

X_train, y_train = make_windows(scaled, lookback, horizon, lookback,  train_end)
X_val,   y_val   = make_windows(scaled, lookback, horizon, train_end, val_end)
X_test,  y_test  = make_windows(scaled, lookback, horizon, val_end,   n)

# CNN parameters
n_filters = 32
filter_width = 2

model = models.Sequential([
    # Input layer
    layers.Input(shape=(None, 1)),

    # Dilated causal convolutional layers
    layers.Conv1D(
        filters=n_filters,
        kernel_size=filter_width,
        dilation_rate=1,
        padding="causal",
        activation="relu"
    ),

    layers.Conv1D(
        filters=n_filters,
        kernel_size=filter_width,
        dilation_rate=2,
        padding="causal",
        activation="relu"
    ),

    layers.Conv1D(
        filters=n_filters,
        kernel_size=filter_width,
        dilation_rate=4,
        padding="causal",
        activation="relu"
    ),

    layers.Conv1D(
        filters=n_filters,
        kernel_size=filter_width,
        dilation_rate=8,
        padding="causal",
        activation="relu"
    ),

    layers.Conv1D(
        filters=n_filters,
        kernel_size=filter_width,
        dilation_rate=16,
        padding="causal",
        activation="relu"
    ),
    
    # Keep only the last timestep (it has "seen" the whole 180-day window)
    layers.Lambda(lambda x: x[:, -1, :]),

    # Fully connected layers
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(horizon),

    # Reshape to match y: (samples, 14, 1)
    layers.Reshape((horizon, 1))
])

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

### Training

# Checks error on validation set, stops if no improvement after 8 epochs
# This also helps with preventing overfitting
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

# Train the model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, # Max, it is likely to end earlier
    batch_size=32, # Look at 32 examples, adjust weights, move onto next 32
    callbacks=[early_stop],
    verbose=2
)

# Predict
pred = model.predict(X_test)

# Scale back to celsius so we can interpret results
def to_celsius(a):
    return scaler.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)

pred_c = to_celsius(pred)
true_c = to_celsius(y_test)

model.summary()

# Visualizing results
def plot_forecast(
    df, y_test, pred_c,
    test_start, lookback=30, horizon=14,
    window_idx=0
):

    dates = df["date"].values

    # Find the starting index of this forecast
    forecast_start = test_start + window_idx

    # Show only the 7 days immediately before the forecast
    display_window = 7

    # Future dates for the selected forecast
    future_dates = dates[
        forecast_start : forecast_start + horizon
    ]

    # Actual and predicted temperatures for the 14-day forecast
    actual = to_celsius(y_test[window_idx]).flatten()
    predicted = pred_c[window_idx].flatten()

    plt.figure(figsize=(13, 6))

    # Actual temperatures throughout the historical and test periods
    plt.plot(
        dates, df["temp_c"].values,
        label="Actual Temperature",
        color="black",
        linewidth=1.5
    )

    # Selected 14-day CNN forecast
    plt.plot(
        future_dates, predicted,
        label="Predicted Temperature",
        color="green",
        marker="o",
        linestyle="--",
        linewidth=2
    )

    # Highlight actual values during the forecast period
    plt.plot(
        future_dates, actual,
        label="Actual Forecast-Period Temperature",
        color="orange",
        marker="o",
        linewidth=2
    )

    # Forecast origin
    plt.axvline(
        future_dates[0],
        linestyle=":",
        color="gray",
        label="Forecast Origin"
    )

    plt.xlabel("Date")
    plt.ylabel("Soil Temperature (°C)")
    plt.title("14-Day Soil Temperature Forecast")
    plt.xlim(
        dates[forecast_start - display_window],
        future_dates[-1]
    )
    plt.legend()
    plt.xticks(rotation=30)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "graphs/forecast_results.png",
        dpi=300,
        bbox_inches="tight"
    )


plot_forecast(
    df, y_test, pred_c,
    test_start=val_end,
    window_idx=94
)

def plot_rolling_averages(df, pred_c, test_start, test_end = n, window=7):

    # Actual observations throughout the test period
    actual = df["temp_c"].iloc[test_start:test_end-13].values
    dates = df["date"].iloc[test_start:test_end-13].values

    # First prediction from each forecast window:
    # one-day-ahead rolling predictions
    predictions = pred_c[:, 0, 0]

    pred_dates = dates[:len(predictions)]

    # Calculate rolling averages
    actual_avg = (
        pd.Series(actual)
        .rolling(window=window, min_periods=1)
        .mean()
    )

    pred_avg = (
        pd.Series(predictions)
        .rolling(window=window, min_periods=1)
        .mean()
    )

    # Plot
    plt.figure(figsize=(13, 6))

    plt.plot(
        dates, actual,
        color="black",
        alpha=0.45,
        linewidth=1,
        label="Actual Temperature"
    )

    plt.plot(
        dates, actual_avg,
        color="blue",
        linewidth=2,
        linestyle="--",
        label=f"{window}-Day Average Actual"
    )

    plt.plot(
        pred_dates, pred_avg,
        color="red",
        linewidth=2,
        linestyle=":",
        label=f"{window}-Day Average Prediction"
    )

    plt.xlabel("Date")
    plt.ylabel("Soil Temperature (°C)")
    plt.title("Actual vs Predicted Soil Temperature Trends")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig("graphs/forecast_results_averages.png", dpi=300, bbox_inches='tight')

plot_rolling_averages(
    df,
    pred_c,
    test_start=val_end,
    window=7
)

# Final MAE and RMSE
mae  = np.mean(np.abs(pred_c - true_c))
rmse = np.sqrt(np.mean((pred_c - true_c) ** 2))

print(f"CNN MAE:  {mae:.2f} °C")
print(f"CNN RMSE: {rmse:.2f} °C")

# Compare this with baseline 
# (predict the temp of next 14 days is the same as last day the model saw)
last_c = to_celsius(X_test[:, -1:, :])             # last known day, (95, 1, 1)
baseline = np.repeat(last_c, horizon, axis=1)      # repeat it 14 times

base_mae = np.mean(np.abs(baseline - true_c))
print(f"Baseline MAE: {base_mae:.2f} °C")


### Results

# lookback = 30, dilation_rates = [1,2,4,8,16]
# CNN MAE:  1.06 °C
# CNN RMSE: 1.36 °C
# Baseline MAE: 1.38 °C

# Performs slightly better than the baseline.
