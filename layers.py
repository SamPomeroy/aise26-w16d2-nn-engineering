import torch
import torch.nn as nn

class LearnedAffine(nn.Module):
    """
    y = scale * x + bias
    """
    def __init__(self, features: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, x):
        return x * self.scale + self.bias
