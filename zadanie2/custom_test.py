import pytest
import torch
from torch import nn

# Warstwa
class Custom(torch.nn.Module):
    def __init__(self, K, input, output):
        super().__init__()
        self.K = K
        in_part = input // K
        out_part = output // K
        self.weight = torch.nn.Parameter(torch.randn(in_part, out_part))
        self.b = torch.nn.Parameter(torch.zeros(out_part))


    def forward(self, x):
        parts = torch.chunk(x, self.K, dim = 1)
        output = [p @ self.weight + self.b for p in parts]
        return torch.cat(output, dim = 1)


# Testy
def test_output_shape():
    layer = Custom(K = 2, input = 8, output = 4)
    x = torch.randn(2, 4)
    y = layer(x)
    assert y.shape == (2, 4)


def test_parameters():
    layer = Custom(K = 2, input = 4, output = 8)
    p = list(layer.parameters())
    assert len(p) == 2
    assert p[0].shape == (2, 4)
    assert p[1].shape == (4, )



def test_exact_values():
    layer = Custom(K = 2, input = 4, output = 4)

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
    layer = Custom(K = 2, input = 4, output = 4)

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
    custom = Custom(K = 1, input=3, output=4)
    linear = nn.Linear(3, 4)

    with torch.no_grad():
        linear.weight.copy_(custom.weight.T)
        linear.bias.copy_(custom.b)

    x = torch.randn(5, 3)
    assert torch.allclose(custom(x), linear(x), atol=1e-5)

