"""TRAIN: the training loop and the scores."""
import copy                   # to keep a copy of the best model

import torch                  # PyTorch
from torch import nn          # loss function

from config import EPOCHS, SEED       # settings
from data import make_loaders         # data
from model import SmogNet             # our network

loss_function = nn.CrossEntropyLoss()  # loss for choosing between classes


def evaluate(model, loader):
    """Check the model on data without training it."""
    model.eval()                                 # dropout OFF
    total_loss, answers, guesses = 0.0, [], []   # empty boxes
    with torch.no_grad():                        # do not calculate gradients
        for x, y in loader:                      # each batch
            scores = model(x)                    # forward
            total_loss += loss_function(scores, y).item() * len(y)  # add the loss
            answers += y.tolist()                # true classes
            guesses += scores.argmax(1).tolist()  # class with the highest score
    pairs = list(zip(answers, guesses))          # (true, guess)
    tp = pairs.count((1, 1))                     # smog, said smog
    fp = pairs.count((0, 1))                     # false alarm
    fn = pairs.count((1, 0))                     # missed smog
    tn = pairs.count((0, 0))                     # clean, said clean
    precision = tp / (tp + fp) if tp + fp else 0.0  # how many alarms were right
    recall = tp / (tp + fn) if tp + fn else 0.0     # how many smog days we caught
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0  # balance of both
    return {"loss": total_loss / len(answers), "accuracy": (tp + tn) / len(answers),
            "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def train_model(hidden=32, dropout=0.2, lr=0.005, batch_size=64, weight_decay=0.0001, epochs=EPOCHS):
    """Train one model and return it with the loss history."""
    torch.manual_seed(SEED)                              # repeatable result
    train_loader, val_loader, _ = make_loaders(batch_size)  # test data is NOT used here
    model = SmogNet(hidden, dropout)                     # new network
    all_x = train_loader.dataset.x                       # training inputs only
    model.mean.copy_(all_x.mean(0))                      # learn average from train only
    model.std.copy_(all_x.std(0).clamp(min=1e-6))        # learn spread (never 0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)  # updates weights

    history, best_loss, best_state, best_epoch = [], float("inf"), None, 0  # trackers
    for epoch in range(1, epochs + 1):                   # repeat many times
        model.train()                                    # dropout ON
        total = 0.0                                      # loss of this epoch
        for x, y in train_loader:                        # each batch
            optimizer.zero_grad()                        # 1. remove old gradients
            scores = model(x)                            # 2. forward: make guesses
            loss = loss_function(scores, y)              # 3. how wrong are we
            loss.backward()                              # 4. find gradients
            optimizer.step()                             # 5. update the weights
            total += loss.item() * len(y)                # add the loss
        val = evaluate(model, val_loader)                # check on validation
        history.append({"epoch": epoch, "train_loss": total / len(train_loader.dataset),
                        "val_loss": val["loss"], "val_f1": val["f1"]})  # remember
        if val["loss"] < best_loss:                      # better than before
            best_loss, best_epoch = val["loss"], epoch   # save the number
            best_state = copy.deepcopy(model.state_dict())  # save the weights
    model.load_state_dict(best_state)                    # go back to the best epoch
    return model, history, best_loss, best_epoch         # results


if __name__ == "__main__":                               # run: python train.py
    model, history, best_loss, best_epoch = train_model()  # quick training
    print("Best epoch:", best_epoch, "| val loss:", round(best_loss, 4))
    print("Val F1:", round(evaluate(model, make_loaders(64)[1])["f1"], 3))