# SmogNet Pakistan (Project 3: PyTorch + MLflow)

A neural network that predicts if tomorrow will be a smog day in Lahore, Faisalabad, Islamabad and Karachi.

## Live Link

https://smog-pytorch-mlflow-f6njnohfq9wb8z8mdtdyfa.streamlit.app/

## Problem

Smog harms health. If people know one day early, they can wear masks and plan outdoor work. A smog day means the average PM2.5 of the day is 75 µg/m³ or more.

## Solution

1. Take the clean daily data made in our Project 1.
2. Turn every row into 13 numbers (tensors).
3. Train a small PyTorch neural network with 2 output classes: **No smog** and **Smog**.
4. Tune it with Optuna and track every run with MLflow.
5. Show the prediction in a Streamlit web app.

## Data

- **File:** `data/daily_smog.csv`, 6,248 daily rows, 2022-09-05 to 2026-12-14.
- **Source:** Open-Meteo Air Quality API (PM2.5, NO2) and Archive API (wind speed).
- **Inputs (13):** PM2.5, 7-day average PM2.5, NO2, wind speed, season (5 columns), city (4 columns).
- **Target:** `smog_tomorrow` (0 or 1).

| Split | Dates | Rows |
|---|---|---|
| Train | before 2024-09-01 | 2,908 |
| Validation | 2024-09-01 to 2025-08-31 | 1,460 |
| Test | from 2025-09-01 | 1,880 |

We split by date so the model never learns from the future.

## Model

| Part | Choice |
|---|---|
| Layers | 13 -> hidden -> hidden/2 -> 2 (with bias) |
| Activation | ReLU |
| Regularization | Dropout, weight decay, best validation epoch is kept |
| Loss | CrossEntropyLoss |
| Optimizer | Adam, 60 epochs |

The mean and spread used for scaling come from the training data only.

## Hyperparameter tuning (Optuna, 15 runs)

| Hyperparameter | Range |
|---|---|
| hidden | 16, 32, 64 |
| dropout | 0 to 0.4 |
| learning rate | 0.0005 to 0.02 |
| batch size | 32, 64, 128 |
| weight decay | 0.00001 to 0.01 |

The best run is the one with the lowest validation loss. The test data is used only for the final model.

## MLflow tracking

- **Saved for runs:** parameters, train loss, validation loss, validation F1.
- **Saved for the final model:** test metrics, `results.json`, `history.csv`, `loss_curve.png` and the model itself.

## Results (test data)

| Method | Accuracy | F1 |
|---|---|---|
| Our network | 0.911 | 0.793 |
| Simple guess "tomorrow = today" | 0.904 | 0.782 |

Precision is 0.809 and recall is 0.777. The network caught 321 of 413 smog days, missed 92 and gave 76 false alarms.

**Best settings:** hidden 32, dropout about 0.37, learning rate about 0.008, batch size 64, weight decay about 0.007, best epoch 34. Numbers can change a little on another computer.

![Loss curves](reports/loss_curve.png)

## Limitations

- The network is only slightly better than the simple guess.
- It does not know tomorrow's weather (wind or rain forecast), so sudden changes are hard to predict.
- Past data are Open-Meteo model estimates, not ground sensor readings.
- It works only for the 4 listed cities.
- Smog days are fewer than normal days, so accuracy alone is not enough. We also report F1 and recall.
- The loss curves show no clear point where overfitting starts.
- The app uses saved data. It is not a live health warning system.

## Possible improvements

- Add tomorrow's weather forecast as an input.
- Use ground sensor data.
- Try hourly data with a time series model.

## File structure

```
config.py                 all settings
data.py                   Dataset, DataLoader, date splits (Noor)
model.py                  SmogNet neural network
train.py                  training loop and scores
tune.py                   Optuna tuning, MLflow logging, saves the model (Fatima)
predict.py                loads the MLflow model and predicts (Noor)
app.py                    Streamlit web app
.streamlit/config.toml    app colours
data/daily_smog.csv       clean data
models/model.pt           final model used by the app
reports/                  results, loss history, tuning trials, loss curve
requirements.txt          libraries for the app
requirements-train.txt    libraries for training
```

## How to run (Windows, Python 3.12)

```
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements-train.txt
python tune.py
python predict.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
streamlit run app.py
```

## Team members and their work

| Member | Work |
|---|---|
| Tahreem Anees | Repository, settings, data setup, Streamlit app, deployment |
| Noor | Data loading and splits (`data.py`), prediction (`predict.py`) |
| Sehrish | Neural network (`model.py`), training loop (`train.py`) |
| Fatima | Tuning and MLflow tracking (`tune.py`), README |