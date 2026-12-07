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

# Model structures

## MODEL 1 (n_filters = 32, filter_width = 2, dilation_rate = 1, 2, 4, 8, 16)
n_filters = 32
filter_width = 2

model1 = models.Sequential([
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
    
    # Keep only the last timestep
    layers.Lambda(lambda x: x[:, -1, :]),

    # Fully connected layers
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(horizon),

    # Reshape to match y: (samples, 14, 1)
    layers.Reshape((horizon, 1))
])

## MODEL 2 (n_filters = 16, filter_width = 2, dilation_rate = 1, 2, 4, 8)
n_filters = 16
filter_width = 2

model2 = models.Sequential([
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
    
    # Keep only the last timestep
    layers.Lambda(lambda x: x[:, -1, :]),

    # Fully connected layers
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(horizon),

    # Reshape to match y: (samples, 14, 1)
    layers.Reshape((horizon, 1))
])

## MODEL 3 (n_filters = 32, filter_width = 2, dilation_rate = 1, 2, 4, 8, 16, 32)
n_filters = 32
filter_width = 2

model3 = models.Sequential([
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

    layers.Conv1D(
        filters=n_filters,
        kernel_size=filter_width,
        dilation_rate=32,
        padding="causal",
        activation="relu"
    ),
    
    # Keep only the last timestep
    layers.Lambda(lambda x: x[:, -1, :]),

    # Fully connected layers
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(horizon),

    # Reshape to match y: (samples, 14, 1)
    layers.Reshape((horizon, 1))
])

model1.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model2.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model3.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)


# Training and selecting the best model based on validation loss

# Checks error on validation set, stops if no improvement after 8 epochs
# This also helps with preventing overfitting
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

# Train the model
model1_fit = model1.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, 
    batch_size=32, # Look at 32 examples, adjust weights, move onto next 32
    callbacks=[early_stop],
    verbose=False
)

model2_fit = model2.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, 
    batch_size=32, 
    callbacks=[early_stop],
    verbose=False
)

model3_fit = model3.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, 
    batch_size=32,
    callbacks=[early_stop],
    verbose=False
)

val_loss_1, val_mae_1 = model1.evaluate(
    X_val, y_val, verbose=0
)

val_loss_2, val_mae_2 = model2.evaluate(
    X_val, y_val, verbose=0
)

val_loss_3, val_mae_3 = model3.evaluate(    
    X_val, y_val, verbose=0
)

print(f"Model 1: val_loss={val_loss_1:.4f}, val_mae={val_mae_1:.4f}")
print(f"Model 2: val_loss={val_loss_2:.4f}, val_mae={val_mae_2:.4f}")
print(f"Model 3: val_loss={val_loss_3:.4f}, val_mae={val_mae_3:.4f}")

best_model = model1_fit # it seems like model1 got the lowest MAE, so we will choose this model for our predictions.
## Based on this decision, we used this configuration for our notebook. 

# Predict

pred = model1.predict(X_test)

# Scale back to celsius so we can interpret results
def to_celsius(a):
    return scaler.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)

pred_c = to_celsius(pred)
true_c = to_celsius(y_test)

model1.summary()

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

# Visualizations 
# Forecast error by horizon
days = np.arange(1, horizon + 1)
cnn_by_day  = np.abs(pred_c - true_c).mean(axis=(0, 2))
base_by_day = np.abs(baseline - true_c).mean(axis=(0, 2))

plt.figure(figsize=(7, 4))
plt.plot(days, cnn_by_day, marker="o", label="CNN")
plt.plot(days, base_by_day, marker="o", linestyle="--", label="Persistence baseline")
plt.xlabel("Days ahead")
plt.ylabel("Mean absolute error (°C)")
plt.title("Forecast error by horizon (test set)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("graphs/forecast_error_by_horizon.png", dpi=300, bbox_inches='tight')

# Calculate forecast errors and plot predictions alongside observations.
def plot_forecast(window_idx, ax, history_days=7):
    start = val_end + window_idx                      # first forecast day in the full series
    dates = df["date"].values
    f_dates = dates[start : start + horizon]
    h_dates = dates[start - history_days : start]

    ax.plot(h_dates, df["temp_c"].values[start - history_days : start], color="black", label="Recent observations")
    ax.plot(f_dates, true_c[window_idx].ravel(), color="orange", marker="o", label="Actual")
    ax.plot(f_dates, pred_c[window_idx].ravel(), color="green", marker="o", linestyle="--", label="CNN forecast")
    ax.axvline(f_dates[0], color="gray", linestyle=":")
    ax.set_ylabel("Soil temperature (°C)")
    ax.grid(alpha=0.3)
    ax.tick_params(axis="x", rotation=30)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
plot_forecast(0, axes[0])
plot_forecast(len(X_test) - 1, axes[1])
axes[0].set_title("First test window")
axes[1].set_title("Last test window")
axes[0].legend()
plt.tight_layout()

plt.savefig("graphs/predictions_across_first_and_last_windows.png", dpi=300, bbox_inches='tight')