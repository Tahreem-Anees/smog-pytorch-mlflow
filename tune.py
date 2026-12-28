"""TUNE: try many settings with Optuna, log everything in MLflow, save the best model."""
import json                       # save results as text
import os                         # make folders

import mlflow                     # experiment tracking
import mlflow.pytorch             # save PyTorch models in MLflow
import optuna                     # automatic tuning
import pandas as pd               # tables
import torch                      # PyTorch
from matplotlib.figure import Figure  # charts

from config import *              # all settings
from data import make_loaders, split_data  # data
from train import train_model, evaluate    # training and scores


def log_history(history):
    """Send the loss of every epoch to MLflow."""
    for row in history:                                             # each epoch
        mlflow.log_metrics({"train_loss": row["train_loss"], "val_loss": row["val_loss"],
                            "val_f1": row["val_f1"]}, step=row["epoch"])


def objective(trial):
    """One trial = one set of hyperparameters = one MLflow run."""
    params = {                                                      # ranges to search
        "hidden": trial.suggest_categorical("hidden", [16, 32, 64]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
        "lr": trial.suggest_float("lr", 0.0005, 0.02, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "weight_decay": trial.suggest_float("weight_decay", 0.00001, 0.01, log=True),
    }
    with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):  # child run
        mlflow.log_params(params)                                   # save settings
        _, history, best_loss, best_epoch = train_model(**params)   # train
        log_history(history)                                        # save losses
        mlflow.log_metrics({"best_val_loss": best_loss, "best_epoch": best_epoch})
    return best_loss                                                # smaller is better


def main():
    os.makedirs("models", exist_ok=True)                            # folder for model
    os.makedirs("reports", exist_ok=True)                           # folder for results
    mlflow.set_tracking_uri(TRACKING_URI)                           # where to save runs
    mlflow.set_experiment(EXPERIMENT)                               # experiment name

    with mlflow.start_run(run_name="tuning"):                       # parent run
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=TRIALS)                  # run all trials
    study.trials_dataframe().to_csv("reports/trials.csv", index=False)  # table of trials

    params = study.best_params                                      # best settings
    with mlflow.start_run(run_name="final-model") as run:           # final run
        model, history, best_loss, best_epoch = train_model(**params)  # train again
        log_history(history)                                        # losses
        test = evaluate(model, make_loaders(256)[2])                # test set used ONE time
        _, _, test_table = split_data()                             # test rows
        same = test_table["smog_today"] == test_table["smog_tomorrow"]  # simple guess is right
        caught = ((test_table["smog_today"] == 1) & (test_table["smog_tomorrow"] == 1)).sum()
        guessed, real = test_table["smog_today"].sum(), test_table["smog_tomorrow"].sum()
        baseline = {"accuracy": float(same.mean()), "f1": float(2 * caught / (guessed + real))}

        mlflow.log_params(params)                                   # settings
        mlflow.log_metrics({"best_val_loss": best_loss, "best_epoch": best_epoch})
        mlflow.log_metrics({"test_" + k: v for k, v in test.items()})       # test scores
        mlflow.log_metrics({"baseline_" + k: v for k, v in baseline.items()})  # simple guess scores

        table = pd.DataFrame(history)                               # history table
        table.to_csv("reports/history.csv", index=False)            # save for the app
        fig = Figure(figsize=(8, 4), layout="tight")                # picture
        ax = fig.subplots()                                         # drawing area
        ax.plot(table["epoch"], table["train_loss"], color="#0F766E", label="Train loss")
        ax.plot(table["epoch"], table["val_loss"], color="#5B4B8A", label="Validation loss")
        ax.axvline(best_epoch, color="#64748B", linestyle="--", label=f"Best epoch {best_epoch}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        fig.savefig("reports/loss_curve.png", dpi=130)              # save picture

        info = {"params": params, "runs": TRIALS, "best_epoch": best_epoch,
                "test": test, "baseline": baseline, "run_id": run.info.run_id}
        model_info = mlflow.pytorch.log_model(model, name="model", serialization_format="pickle")
        info["model_uri"] = model_info.model_uri                    # address of logged model
        with open("reports/results.json", "w") as file:             # save results
            json.dump(info, file, indent=2)
        mlflow.log_artifact("reports/results.json")                 # artifact 1
        mlflow.log_artifact("reports/history.csv")                  # artifact 2
        mlflow.log_artifact("reports/loss_curve.png")               # artifact 3

    torch.save({"hidden": params["hidden"], "dropout": params["dropout"],
                "state": model.state_dict()}, MODEL_FILE)           # small file for the app
    print(json.dumps(info, indent=2))                               # show results


if __name__ == "__main__":                                          # run: python tune.py
    main()
