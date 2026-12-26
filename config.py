"""All settings of the project are in this one file."""
CSV_FILE = "data/daily_smog.csv"        # clean data made in Project 1
MODEL_FILE = "models/model.pt"          # final model used by the web app
TRACKING_URI = "sqlite:///mlflow.db"    # MLflow saves its runs in this file
EXPERIMENT = "smog-tomorrow"            # experiment name in MLflow

NUMBERS = ["pm2_5", "pm2_5_7day", "no2", "wind_speed"]            # number columns
SEASONS = ["Winter", "Spring", "Summer", "Monsoon", "Post-monsoon"]  # season names
CITIES = ["Faisalabad", "Islamabad", "Karachi", "Lahore"]         # city names
FEATURES = NUMBERS + SEASONS + CITIES   # all inputs of the model (4 + 5 + 4 = 13)
CLASSES = ["No smog", "Smog"]           # unique classes of smog_tomorrow (0 and 1)

TRAIN_END = "2024-09-01"   # days before this date = training
VAL_END = "2025-09-01"     # days before this date = validation, after it = test
EPOCHS = 60                # one epoch = the model sees all training rows once
TRIALS = 15                # number of Optuna tuning runs
SEED = 42                  # same random numbers on every run