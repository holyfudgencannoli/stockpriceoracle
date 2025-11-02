import yfinance as yf #python -m pip install yfinance
import numpy as np #python -m pip install numpy
import torch #python -m pip install torch
import torch.nn as nn
import matplotlib.pyplot as plt #python -m pip install matplotlib
import pandas as pd #python -m pip install pandas
from datetime import timedelta, datetime
import random
from utils import save_model_package, load_model_package
from model import PriceLSTM
import os


ticker_symbol = input("Which Ticker would you like to see predicted (Capitalized Ticker Symbol)? ")

# set constants to ensure reproducibility
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False



# download ticker historical data
# ticker_symbol = "AAPL"
dat = yf.Ticker(ticker_symbol)
df = dat.history(period=f'36mo')  #length of data for training (months)
saved_folder = "saved_models"

if df.empty:
    raise ValueError(f"No data returned for {ticker_symbol}. Check ticker or network connection.")

# use the closing prices and dates
prices = df['Close'].values.astype(np.float32)
dates = df.index.to_pydatetime()

# normalize prices by average and standard deviation
mean = prices.mean()
std = prices.std()
if std == 0:
    raise ValueError("Standard deviation of prices is zero. This data cannot be normalized.")
prices_norm = (prices - mean) / std

# create two-day sequences for training data
def create_sequences(data, seq_len=10):
    samples, targets = [], []
    for i in range(len(data) - seq_len):
        samples.append(data[i:i+seq_len])
        targets.append(data[i+seq_len])
    return np.array(samples), np.array(targets)

seq_len = 10 # number of prices in training data sample "x" ("y" is target)
samples, targets = create_sequences(prices_norm, seq_len)
if len(samples) == 0:
    raise ValueError("Not enough data points to create sequences. Try lowering seq_len.")

X = torch.tensor(samples).unsqueeze(-1)  # (samples, seq_len, 1)
y = torch.tensor(targets).unsqueeze(-1)  # (samples, 1)


# =========================
# Check if saved model exists
# =========================
os.makedirs(saved_folder, exist_ok=True)
model_files = [f for f in os.listdir(saved_folder) if f.startswith(ticker_symbol) and f.endswith(".pth")]

fine_tune_epochs = 2000  # smaller number than initial training
fine_tune_lr = 0.00001    # smaller learning rate for fine-tuning

if model_files:
    model_files.sort()
    model_path = os.path.join(saved_folder, model_files[-1])
    norm_file = model_path.replace(".pth", "_norm.npz")
    model, mean, std = load_model_package(PriceLSTM, model_path, norm_file)
    
    print(f"🔄 Fine-tuning model for {fine_tune_epochs} epochs...")
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), fine_tune_lr)  # much smaller LR

    batch_size = 32
    model.train()
    for epoch in range(fine_tune_epochs):
        permutation = torch.randperm(X.size()[0])
        for i in range(0, X.size()[0], batch_size):
            indices = permutation[i:i+batch_size]
            batch_x, batch_y = X[indices], y[indices]
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"Fine-tune Epoch {epoch+1}/{fine_tune_epochs}, Loss: {loss.item():.6f}")

else:
    # Train model if no saved one exists
    # declare defined model from model.py
    model = PriceLSTM()

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # train the model, (forward pass, optimize, backward propagation for each epoch)
    epochs = 750
    print_every = 50  # how often to print loss

    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(X)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % print_every == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")

    # save the trained model
    save_model_package(model, mean, std, ticker_symbol, folder=saved_folder)



# predict future days with model forcasting
model.eval()
future_days = 10
last_seq = prices_norm[-seq_len:].tolist()
future_preds = []

for _ in range(future_days):
    seq_tensor = torch.tensor(last_seq[-seq_len:]).unsqueeze(0).unsqueeze(-1)
    with torch.no_grad():
        pred = model(seq_tensor).item()
    future_preds.append(pred)
    last_seq.append(pred)

# rescale predictions
future_preds_rescaled = np.array(future_preds) * std + mean
preds_train = model(X).detach().numpy() * std + mean

# this function generates dates from the integer numbered days
last_date = df.index[-1]

# Approximate 10 *trading* days ahead (skip weekends)
future_dates = []
current_date = last_date
while len(future_dates) < future_days:
    current_date += timedelta(days=1)
    if current_date.weekday() < 5:  # Monday-Friday
        future_dates.append(current_date)

# print the forecast predictions
print(f"\n=== {future_days}-Day Forecasted {ticker_symbol} Prices (USD) ===")
for d, p in zip(future_dates, future_preds_rescaled):
    print(f"{d.strftime('%Y-%m-%d')}: ${p:.2f}")

# plot the results with real dates for clarity
plt.figure(figsize=(12,6))

# plot original training data
plt.plot(dates, prices, label="Actual Price", color="blue")

# plot the model fit, (test predictions while training model)
train_dates = dates[seq_len:]
plt.plot(train_dates, preds_train, label="Predicted (Train)", color="orange")

# plot forecast of future prices
plt.plot(future_dates, future_preds_rescaled, 'ro--', label=f"Next {future_days} Days Forecast")

plt.title(f"{ticker_symbol} {future_days}-Day Price Forecast (LSTM)")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
