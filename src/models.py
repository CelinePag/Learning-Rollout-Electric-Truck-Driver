"""The learned models: for every (state, action) row, its predicted regret
("cost"), the probability that it is feasible in all scenarios of the LA
("feas"), and the LA's charging duration ("tauc").

Three multilayer perceptrons in models/<tag>_torch.pt, inputs standardized
with the mean and std of the training rows stored in the checkpoint.
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import paths


def _mlp(n_in, hidden, dropout=0.0):
    from torch import nn
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.SiLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def split_net(config):
    """One network per output, each trained to its own best epoch."""
    from torch import nn

    class SplitNet(nn.Module):
        HEADS = ("cost", "feas", "tauc")

        def __init__(self):
            super().__init__()
            self.cost = _mlp(config["n_in"], config["hidden"], config.get("dropout", 0.0))
            self.feas = _mlp(config["n_in"], config["hidden_aux"], config.get("dropout", 0.0))
            self.tauc = _mlp(config["n_in"], config["hidden_aux"], config.get("dropout", 0.0))

        def forward(self, x):
            return self.cost(x).squeeze(-1), self.feas(x).squeeze(-1), self.tauc(x).squeeze(-1)
    return SplitNet()


def meta(tag):
    with open(os.path.join(paths.MODELS, f"{tag}_meta.json")) as fh:
        return json.load(fh)


class Net:
    def __init__(self, tag):
        import torch
        ck = torch.load(os.path.join(paths.MODELS, f"{tag}_torch.pt"), map_location="cpu",
                        weights_only=True)
        self.net = split_net(ck["config"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.mean, self.std = ck["mean"].numpy(), ck["std"].numpy()
        torch.set_num_threads(1)

    def _forward(self, rows):
        import torch
        x = torch.from_numpy(((rows - self.mean) / self.std).astype(np.float32))
        with torch.no_grad():
            return self.net(x)

    def predict(self, rows):
        import torch
        c, f, _ = self._forward(rows)
        return c.numpy().astype(np.float64), torch.sigmoid(f).numpy()

    def predict_tauc(self, rows):
        # one row at a time, as the policy asks for one charging duration
        return np.array([float(self._forward(rows[i:i + 1])[2][0]) for i in range(len(rows))])


def load(tag):
    return Net(tag)
