"""PREDICT: load the model from MLflow and predict one row."""
import json                  # read results

import mlflow.pytorch        # load MLflow models
import torch                 # PyTorch

from config import TRACKING_URI, CLASSES   # settings
from data import split_data, make_features  # data tools

mlflow.set_tracking_uri(TRACKING_URI)                 # same place where tune.py saved
with open("reports/results.json") as file:            # written by tune.py
    uri = json.load(file)["model_uri"]                # address of the logged model

model = mlflow.pytorch.load_model(uri)                # load the model
model.eval()                                          # dropout OFF

row = split_data()[2].tail(1)                         # newest test row
with torch.no_grad():                                 # no gradients
    chance = torch.softmax(model(make_features(row)), dim=1)[0]  # scores -> probabilities

print("City:", row["city"].iloc[0], "| Date:", row["date"].iloc[0])
print("Prediction for next day:", CLASSES[int(chance.argmax())])
print("Chance of smog:", round(float(chance[1]) * 100, 1), "%")
print("Real answer:", CLASSES[int(row["smog_tomorrow"].iloc[0])])