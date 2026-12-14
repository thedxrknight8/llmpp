"""Fixed reference for the C++ column-vector Linear layer.

Run: python3 linear_reference.py (requires PyTorch).
PyTorch uses input rows and computes X @ W.T + b; the C++ layer uses
input columns and computes W @ x + b. The weight storage is identical.
"""

import torch


def main():
    weights = torch.tensor([
        [1.0, 2.0, 3.0],
        [-1.0, 0.0, 2.0],
        [0.5, -0.5, 1.0],
        [2.0, 1.0, -1.0],
    ], dtype=torch.float32)
    bias = torch.tensor([0.5, -1.0, 2.0, 0.0], dtype=torch.float32)
    x = torch.tensor([[1.0, 2.0, -1.0]], dtype=torch.float32)

    layer = torch.nn.Linear(in_features=3, out_features=4)
    with torch.no_grad():
        layer.weight.copy_(weights)
        layer.bias.copy_(bias)
        output = layer(x)

    expected = torch.tensor([[2.5, -4.0, 0.5, 5.0]])
    torch.testing.assert_close(output, expected, rtol=0, atol=0)

    print("Weights (4 x 3):\n", layer.weight.detach())
    print("Bias as C++ column (4 x 1):\n", bias.reshape(-1, 1))
    print("Input as C++ column (3 x 1):\n", x.T)
    print("PyTorch output (1 x 4):\n", output)
    print("Expected C++ output (4 x 1):\n", output.T)


if __name__ == "__main__":
    main()
