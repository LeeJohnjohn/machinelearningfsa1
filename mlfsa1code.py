import os, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# =============================================================
# 1. DATA COLLECTION & PRE-PROCESSING  (Q1)
# =============================================================
print("=" * 60)
print("QUESTION 1 — Data Collection & Pre-processing")
print("=" * 60)


TICKER     = "AAPL"
START_DATE = "2024-01-01"
END_DATE   = "2026-06-05"
print(f"Downloading {TICKER} ({START_DATE} -> {END_DATE}) ...")
raw = yf.download(TICKER, start=START_DATE, end=END_DATE, progress=False)

if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.get_level_values(0)

df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
df.index.name = "Date"
before = len(df)
df = df.dropna()
print(f"Rows before/after dropna: {before} -> {len(df)}")

n = len(df)
df.to_csv("AAPL_data.csv")
print(f"Dataset shape  : {df.shape}  ({n} trading days)")
print(f"Date range     : {df.index[0].date()} -> {df.index[-1].date()}")
print(f"Close price    : min={df['Close'].min():.2f}  max={df['Close'].max():.2f}")
print(f"\nMissing values:\n{df.isnull().sum()}")


fig, axes = plt.subplots(2, 1, figsize=(12, 7))
axes[0].plot(df.index, df["Close"], color="#1f77b4", linewidth=1.2)
axes[0].set_title(f"AAPL Closing Price — Raw ({START_DATE[:7]} to {END_DATE[:7]})", fontsize=13)
axes[0].set_ylabel("Price (USD)")
axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
axes[0].grid(alpha=0.3)

roll_mean = df["Close"].rolling(20).mean()
roll_std  = df["Close"].rolling(20).std()
axes[1].plot(df.index, df["Close"], color="#1f77b4", linewidth=0.9, label="Close")
axes[1].plot(df.index, roll_mean,   color="orange",  linewidth=1.5, label="20-day MA")
axes[1].fill_between(df.index, roll_mean - 2*roll_std, roll_mean + 2*roll_std,
                     color="orange", alpha=0.15, label="+/-2 Sigma Band")
axes[1].set_title("Close Price with 20-Day Rolling Mean & Bollinger Bands", fontsize=13)
axes[1].set_ylabel("Price (USD)")
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

df["MA7"]        = df["Close"].rolling(7).mean()
df["MA20"]       = df["Close"].rolling(20).mean()
df["RSI"]        = 100 - (100 / (
    1 + df["Close"].diff().clip(lower=0).rolling(14).mean()
      / (-df["Close"].diff().clip(upper=0)).rolling(14).mean()
))
df["Volatility"] = df["Close"].rolling(10).std()
df["LogReturn"]  = np.log(df["Close"] / df["Close"].shift(1))

df = df.dropna().copy()
print(f"\nAfter feature engineering: {df.shape}")
print(f"LogReturn stats: mean={df['LogReturn'].mean():.5f}  std={df['LogReturn'].std():.5f}")


FEATURE_COLS = ["LogReturn", "Open", "High", "Low", "Volume",
                "MA7", "MA20", "RSI", "Volatility"]
SEQ_LEN = 30                                      
split_idx = int(0.80 * (len(df) - SEQ_LEN)) + SEQ_LEN

scaler    = MinMaxScaler(feature_range=(0, 1))
lr_scaler = MinMaxScaler(feature_range=(0, 1))

scaler.fit(df[FEATURE_COLS].iloc[:split_idx])
lr_scaler.fit(df[["LogReturn"]].iloc[:split_idx])
data_scaled = scaler.transform(df[FEATURE_COLS])


def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len, 0])   
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

X, y = create_sequences(data_scaled, SEQ_LEN)


split    = int(0.80 * len(X))
X_train  = X[:split];  X_test  = X[split:]
y_train  = y[:split];  y_test  = y[split:]

close_seq_base   = df["Close"].values[SEQ_LEN - 1 : -1]   # P_{t-1} for each sequence
close_train_base = close_seq_base[:split]
close_test_base  = close_seq_base[split:]

print(f"\nSequence length : {SEQ_LEN} days")
print(f"Total sequences : {len(X)}")
print(f"Train / Test    : {len(X_train)} / {len(X_test)}")


# =============================================================
# 3. MODEL DEVELOPMENT & EVALUATION  (Q3)
# =============================================================
print("=" * 60)
print("QUESTION 3 -- Model Development & Evaluation")
print("=" * 60)


class StockDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X)
        self.y = torch.tensor(y).unsqueeze(1)
    def __len__(self):           return len(self.X)
    def __getitem__(self, idx):  return self.X[idx], self.y[idx]

BATCH        = 32
train_loader = DataLoader(StockDataset(X_train, y_train), batch_size=BATCH, shuffle=True)
test_loader  = DataLoader(StockDataset(X_test,  y_test),  batch_size=BATCH, shuffle=False)


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden1=128, hidden2=64, dropout=0.10):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)

        self.fc1   = nn.Linear(hidden2, 16)
        self.tanh  = nn.Tanh()
        self.fc2   = nn.Linear(16, 1)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out    = self.drop1(out)
        out, _ = self.lstm2(out)
        out    = self.drop2(out)
        out    = self.fc1(out[:, -1, :])
        out    = self.tanh(out)
        return self.fc2(out)

INPUT_SIZE = len(FEATURE_COLS)
model      = LSTMModel(INPUT_SIZE)
print(f"\nModel:\n{model}")
print(f"Trainable params: {sum(p.numel() for p in model.parameters()):,}")


MAX_EPOCHS = 100
PATIENCE   = 12
LR         = 0.001
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=6)
train_losses, val_losses = [], []
best_val   = float("inf")
best_state = None
wait       = 0

print(f"\nTraining (max {MAX_EPOCHS} epochs, early-stop patience={PATIENCE}) ...")
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    ep_loss = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ep_loss += loss.item() * len(xb)
    train_losses.append(ep_loss / len(X_train))

    model.eval()
    vl = 0.0
    with torch.no_grad():
        for xb, yb in test_loader:
            vl += criterion(model(xb), yb).item() * len(xb)
    val_losses.append(vl / len(X_test))
    scheduler.step(val_losses[-1])

    if val_losses[-1] < best_val:
        best_val   = val_losses[-1]
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        wait = 0
    else:
        wait += 1
        if wait >= PATIENCE:
            print(f"  Early stop at epoch {epoch}  (best val={best_val:.6f})")
            break

    if epoch % 10 == 0:
        print(f"  Epoch {epoch:3d}  train={train_losses[-1]:.6f}  val={val_losses[-1]:.6f}  patience={wait}/{PATIENCE}")

model.load_state_dict(best_state)
print(f"Best model restored (val loss={best_val:.6f})")


model.eval()
with torch.no_grad():
    y_pred_scaled_train = model(torch.tensor(X_train)).numpy().flatten()
    y_pred_scaled_test  = model(torch.tensor(X_test)).numpy().flatten()

def inv_lr(arr):
    return lr_scaler.inverse_transform(arr.reshape(-1, 1)).flatten()

lr_train_true = inv_lr(y_train)
lr_test_true  = inv_lr(y_test)
lr_train_pred = inv_lr(y_pred_scaled_train)
lr_test_pred  = inv_lr(y_pred_scaled_test)

y_train_true = close_train_base * np.exp(lr_train_true)
y_test_true  = close_test_base  * np.exp(lr_test_true)
y_train_pred = close_train_base * np.exp(lr_train_pred)
y_test_pred  = close_test_base  * np.exp(lr_test_pred)

def metrics(y_true, y_pred, label):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2   = r2_score(y_true, y_pred)
    print(f"\n  {label}")
    print(f"    RMSE : {rmse:.4f}")
    print(f"    MAE  : {mae:.4f}")
    print(f"    MAPE : {mape:.2f} %")
    print(f"    R2   : {r2:.4f}")
    return rmse, mae, mape, r2

print("\n---- LSTM Performance Metrics ----")
tr_rmse, tr_mae, tr_mape, tr_r2 = metrics(y_train_true, y_train_pred, "Train Set")
te_rmse, te_mae, te_mape, te_r2 = metrics(y_test_true,  y_test_pred,  "Test Set")

# Plot A: Loss curves
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(train_losses, label="Train Loss", color="#1f77b4")
ax.plot(val_losses,   label="Val Loss",   color="#ff7f0e")
ax.set_title("LSTM Training vs Validation Loss (MSE on log-returns)", fontsize=13)
ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Plot B: Actual vs Predicted (Test)
test_dates = df.index[SEQ_LEN + split:]
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(test_dates, y_test_true, label="Actual",    color="#1f77b4", linewidth=1.5)
ax.plot(test_dates, y_test_pred, label="Predicted", color="#ff7f0e", linewidth=1.5, linestyle="--")
ax.set_title("LSTM — Actual vs Predicted Close Price (Test Set)", fontsize=13)
ax.set_ylabel("Price (USD)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Plot C: Full timeline
all_dates_train = df.index[SEQ_LEN : SEQ_LEN + split]
all_dates_test  = df.index[SEQ_LEN + split:]
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(df.index[SEQ_LEN:], np.concatenate([y_train_true, y_test_true]),
        label="Actual", color="#1f77b4", linewidth=1.2)
ax.plot(all_dates_train, y_train_pred,
        label="Train Prediction", color="green", linewidth=1.0, alpha=0.7)
ax.plot(all_dates_test, y_test_pred,
        label="Test Prediction",  color="#ff7f0e", linewidth=1.4, linestyle="--")
ax.axvline(df.index[SEQ_LEN + split], color="grey", linestyle=":", linewidth=1.5,
           label="Train/Test Split")
ax.set_title("LSTM — Full Prediction Timeline (Train + Test)", fontsize=13)
ax.set_ylabel("Price (USD)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Plot D: Residuals
residuals = y_test_true - y_test_pred
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].scatter(y_test_pred, residuals, alpha=0.5, color="#1f77b4", s=20)
axes[0].axhline(0, color="red", linewidth=1.2)
axes[0].set_title("Residuals vs Predicted"); axes[0].set_xlabel("Predicted Price (USD)")
axes[0].set_ylabel("Residual (USD)"); axes[0].grid(alpha=0.3)
axes[1].hist(residuals, bins=30, color="#1f77b4", edgecolor="white", alpha=0.8)
axes[1].axvline(0, color="red", linewidth=1.2)
axes[1].set_title("Distribution of Residuals"); axes[1].set_xlabel("Residual (USD)")
axes[1].set_ylabel("Frequency"); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.show()

print("\n" + "=" * 60)
print("QUESTION 4 -- Critical Analysis & Comparison")
print("=" * 60)

# ---- GRU ----
class GRUModel(nn.Module):
    def __init__(self, input_size, hidden1=128, hidden2=64, dropout=0.10):
        super().__init__()
        self.gru1  = nn.GRU(input_size, hidden1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.gru2  = nn.GRU(hidden1, hidden2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc1   = nn.Linear(hidden2, 16)
        self.tanh  = nn.Tanh()
        self.fc2   = nn.Linear(16, 1)

    def forward(self, x):
        out, _ = self.gru1(x)
        out    = self.drop1(out)
        out, _ = self.gru2(out)
        out    = self.drop2(out)
        out    = self.fc1(out[:, -1, :])
        out    = self.tanh(out)
        return self.fc2(out)

gru_model  = GRUModel(INPUT_SIZE)
gru_crit   = nn.MSELoss()
gru_opt    = torch.optim.Adam(gru_model.parameters(), lr=0.001)
gru_sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(
    gru_opt, mode="min", factor=0.5, patience=6)

gru_best_val   = float("inf")
gru_best_state = None
gru_wait       = 0

print("\nTraining GRU comparison model ...")
for epoch in range(1, MAX_EPOCHS + 1):
    gru_model.train(); ep = 0.0
    for xb, yb in train_loader:
        gru_opt.zero_grad()
        loss = gru_crit(gru_model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(gru_model.parameters(), 1.0)
        gru_opt.step(); ep += loss.item() * len(xb)

    gru_model.eval(); vl = 0.0
    with torch.no_grad():
        for xb, yb in test_loader:
            vl += gru_crit(gru_model(xb), yb).item() * len(xb)
    gru_val = vl / len(X_test)
    gru_sched.step(gru_val)

    if gru_val < gru_best_val:
        gru_best_val   = gru_val
        gru_best_state = {k: v.clone() for k, v in gru_model.state_dict().items()}
        gru_wait = 0
    else:
        gru_wait += 1
        if gru_wait >= PATIENCE:
            print(f"  GRU early stop at epoch {epoch}  (best val={gru_best_val:.6f})")
            break
    if epoch % 10 == 0:
        print(f"  Epoch {epoch:3d}  val={gru_val:.6f}")

gru_model.load_state_dict(gru_best_state)
gru_model.eval()
with torch.no_grad():
    gru_pred_scaled = gru_model(torch.tensor(X_test)).numpy().flatten()

y_gru_pred = close_test_base * np.exp(inv_lr(gru_pred_scaled))

gru_rmse = np.sqrt(mean_squared_error(y_test_true, y_gru_pred))
gru_mae  = mean_absolute_error(y_test_true, y_gru_pred)
gru_mape = np.mean(np.abs((y_test_true - y_gru_pred) / y_test_true)) * 100
gru_r2   = r2_score(y_test_true, y_gru_pred)

# ---- Baseline: Naive persistence ----
y_naive     = y_test_true[:-1]
y_naive_act = y_test_true[1:]
naive_rmse  = np.sqrt(mean_squared_error(y_naive_act, y_naive))
naive_mae   = mean_absolute_error(y_naive_act, y_naive)
naive_mape  = np.mean(np.abs((y_naive_act - y_naive) / y_naive_act)) * 100
naive_r2    = r2_score(y_naive_act, y_naive)

print("\n---- Model Comparison Table ----")
print(f"  {'Model':<22} {'RMSE':>8} {'MAE':>8} {'MAPE%':>8} {'R2':>8}")
print("  " + "-" * 58)
print(f"  {'LSTM (proposed)':<22} {te_rmse:>8.3f} {te_mae:>8.3f} {te_mape:>8.2f} {te_r2:>8.4f}")
print(f"  {'GRU (comparison)':<22} {gru_rmse:>8.3f} {gru_mae:>8.3f} {gru_mape:>8.2f} {gru_r2:>8.4f}")
print(f"  {'Naive Persistence':<22} {naive_rmse:>8.3f} {naive_mae:>8.3f} {naive_mape:>8.2f} {naive_r2:>8.4f}")

# ---- Plot E: Comparison ----
test_dates_cmp = df.index[SEQ_LEN + split:]
fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(test_dates_cmp,     y_test_true, color="#1f77b4", linewidth=1.8, label="Actual")
ax.plot(test_dates_cmp,     y_test_pred, color="#ff7f0e", linewidth=1.4, linestyle="--", label="LSTM")
ax.plot(test_dates_cmp,     y_gru_pred,  color="#2ca02c", linewidth=1.2, linestyle="-.", label="GRU")
ax.plot(test_dates_cmp[1:], y_naive,     color="purple",  linewidth=1.0, linestyle=":",  label="Naive Persistence")
ax.set_title("Model Comparison — LSTM vs GRU vs Naive Persistence (Test Set)", fontsize=13)
ax.set_ylabel("Price (USD)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# ---- Plot F: Metrics bar chart ----
models = ["LSTM", "GRU", "Naive"]
rmses  = [te_rmse,  gru_rmse,  naive_rmse]
maes   = [te_mae,   gru_mae,   naive_mae]
r2s    = [te_r2,    gru_r2,    naive_r2]
colors = ["#1f77b4", "#2ca02c", "#9467bd"]
x = np.arange(3)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax_, vals, title in zip(axes, [rmses, maes, r2s], ["RMSE (USD)", "MAE (USD)", "R2 Score"]):
    bars = ax_.bar(x, vals, width=0.6, color=colors, edgecolor="white")
    ax_.set_xticks(x); ax_.set_xticklabels(models, fontsize=10)
    ax_.set_title(title, fontsize=11); ax_.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, vals):
        ax_.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + max(vals) * 0.01,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=9)
plt.suptitle("Performance Metrics — LSTM vs GRU vs Naive Persistence", fontsize=13, y=1.02)
plt.tight_layout()
plt.show()
