"""MODEL: a small neural network."""
import torch                  # PyTorch
from torch import nn          # neural network layers

from config import FEATURES, CLASSES  # input and output names


class SmogNet(nn.Module):
    """13 inputs -> hidden -> hidden/2 -> 2 outputs."""

    def __init__(self, hidden=32, dropout=0.2):
        super().__init__()                                   # start nn.Module
        inputs = len(FEATURES)                               # input size = no. of features
        outputs = len(CLASSES)                               # output size = unique classes
        self.register_buffer("mean", torch.zeros(inputs))    # average of each input (saved)
        self.register_buffer("std", torch.ones(inputs))      # spread of each input (saved)
        self.layers = nn.Sequential(                         # layers run in this order
            nn.Linear(inputs, hidden),                       # layer 1: w*x + bias
            nn.ReLU(),                                       # activation: negative -> 0
            nn.Dropout(dropout),                             # switch off some neurons (training only)
            nn.Linear(hidden, hidden // 2),                  # layer 2
            nn.ReLU(),                                       # activation
            nn.Linear(hidden // 2, outputs),                 # output layer: 2 scores
        )

    def forward(self, x):
        x = (x - self.mean) / self.std                       # scale the inputs
        return self.layers(x)                                # raw scores (logits)


if __name__ == "__main__":                                   # run: python model.py
    x = torch.randn(32, len(FEATURES))                       # fake batch of 32 rows
    print("Input:", tuple(x.shape))                          # shape before layers
    for layer in SmogNet().layers:                           # go layer by layer
        x = layer(x)                                         # pass through the layer
        print(layer.__class__.__name__, "->", tuple(x.shape))  # shape after layer