import pytest
import torch
from torch import nn
import math

# Warstwa
class Custom(torch.nn.Module):
    def __init__(self, K, in_features, out_features):
        super().__init__()
        self.K = K
        in_part = in_features // K
        out_part = out_features // K
        self.weight = torch.nn.Parameter(torch.randn(in_part, out_part) / math.sqrt(in_part))
        self.b = torch.nn.Parameter(torch.zeros(out_part))


    def forward(self, x):
        parts = torch.chunk(x, self.K, dim = 1)
        out_features = [p @ self.weight + self.b for p in parts]
        return torch.cat(out_features, dim = 1)

# Testy
def test_out_features_shape():
    layer = Custom(K = 2, in_features = 8, out_features = 4)
    x = torch.randn(2, 8)
    y = layer(x)
    assert y.shape == (2, 4)


def test_exact_values():
    layer = Custom(K = 2, in_features = 4, out_features = 4)

    X = torch.tensor([
        [1.0, 2.0, 4.0, 8.0],
        [0.0, 5.0, 8.0, 1.0],
        [4.0, 9.0, 3.0, 7.0]
    ])

    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.0, 1.0], [-1.0, 2.0]]))
        layer.b.copy_(torch.tensor([0.0, 0.0]))

    y = layer(X)

    expected = torch.tensor([
            [-2.0, 5.0, -8.0, 20.0],
            [-5.0, 10.0, -1.0, 10.0],
            [-9.0, 22.0, -7.0, 17.0]
    ])
    assert y.shape == (3, 4)
    assert torch.allclose(y, expected)


def test_exact_values_plus_b():
    layer = Custom(K = 2, in_features = 4, out_features = 4)

    X = torch.tensor([
        [1.0, 2.0, 4.0, 8.0],
        [0.0, 5.0, 8.0, 1.0],
        [4.0, 9.0, 3.0, 7.0]
    ])

    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.0, 1.0], [-1.0, 2.0]]))
        layer.b.copy_(torch.tensor([-2.0, 1.0]))

    y = layer(X)

    expected = torch.tensor([
            [-4.0, 6.0, -10.0, 21.0],
            [-7.0, 11.0, -3.0, 11.0],
            [-11.0, 23.0, -9.0, 18.0]
    ])
    assert y.shape == (3, 4)
    assert torch.allclose(y, expected)


def test_k1():
    custom = Custom(K = 1, in_features=3, out_features=4)
    linear = nn.Linear(3, 4)

    with torch.no_grad():
        linear.weight.copy_(custom.weight.T)
        linear.bias.copy_(custom.b)

    x = torch.randn(5, 3)
    assert torch.allclose(custom(x), linear(x), atol=1e-5)

