"""DATA: read the CSV, make the splits, build Dataset and DataLoader."""
import pandas as pd                                 # tables
import torch                                        # PyTorch
from torch.utils.data import Dataset, DataLoader    # data tools of PyTorch

from config import CSV_FILE, NUMBERS, SEASONS, CITIES, TRAIN_END, VAL_END  # settings


def make_features(df):
    """Change a table into 13 number columns."""
    x = df[NUMBERS].astype(float).copy()                    # 4 number columns
    for season in SEASONS:                                  # one column per season
        x[season] = (df["season"] == season).astype(float)  # 1 = yes, 0 = no
    for city in CITIES:                                     # one column per city
        x[city] = (df["city"] == city).astype(float)        # 1 = yes, 0 = no
    return torch.tensor(x.values, dtype=torch.float32)      # table -> tensor


def split_data():
    """Split by date, so the model never learns from the future."""
    df = pd.read_csv(CSV_FILE)                              # read the data
    train = df[df["date"] < TRAIN_END]                      # oldest 2 years
    val = df[(df["date"] >= TRAIN_END) & (df["date"] < VAL_END)]  # next 1 year
    test = df[df["date"] >= VAL_END]                        # newest rows
    return train, val, test                                 # three tables


class SmogDataset(Dataset):
    """Gives PyTorch one row (inputs, answer) at a time."""

    def __init__(self, df):
        self.x = make_features(df)                          # inputs
        self.y = torch.tensor(df["smog_tomorrow"].values, dtype=torch.long)  # answers 0 or 1

    def __len__(self):
        return len(self.y)                                  # number of rows

    def __getitem__(self, i):
        return self.x[i], self.y[i]                         # row number i


def make_loaders(batch_size):
    """DataLoader gives the rows in small groups called batches."""
    train, val, test = split_data()                         # get the splits
    train_loader = DataLoader(SmogDataset(train), batch_size=batch_size, shuffle=True)  # mix rows
    val_loader = DataLoader(SmogDataset(val), batch_size=batch_size)    # no mixing
    test_loader = DataLoader(SmogDataset(test), batch_size=batch_size)  # no mixing
    return train_loader, val_loader, test_loader            # three loaders


if __name__ == "__main__":                                  # run: python data.py
    for name, part in zip(["train", "val", "test"], split_data()):  # each split
        print(name, len(part), "rows, smog share", round(part["smog_tomorrow"].mean(), 3))
    x, y = next(iter(make_loaders(32)[0]))                  # take one batch
    print("One batch:", x.shape, y.shape)                   # shapes of the batch
