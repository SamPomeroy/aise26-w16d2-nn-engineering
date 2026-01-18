import torch
from layers import LearnedAffine

def test_learned_affine():
    layer = LearnedAffine(features=10)
    x = torch.randn(4, 10)
    y = layer(x)

    assert y.shape == x.shape
    assert layer.scale.numel() == 10
    assert layer.bias.numel() == 10

if __name__ == "__main__":
    test_learned_affine()
    print("LearnedAffine sanity check passed.")
