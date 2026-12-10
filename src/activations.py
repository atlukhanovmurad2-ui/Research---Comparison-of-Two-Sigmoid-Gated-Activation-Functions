import torch
from torch import nn


class GatedTanh(nn.Module):
    def forward(self, x):
        return torch.sigmoid(x) * torch.tanh(x)


class GatedErf(nn.Module):
    def forward(self, x):
        return torch.sigmoid(x) * torch.erf(x)


ACTIVATIONS = {
    "gated_tanh": GatedTanh,
    "gated_erf": GatedErf,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
}


def make_activation(name):
    return ACTIVATIONS[name]()
