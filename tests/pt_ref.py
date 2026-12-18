
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import GPT2Config
from transformers.models.gpt2.modeling_gpt2 import GPT2MLP

@torch.no_grad()
def mlp_ref(T, seed=0):
    """Return random input and h.0.mlp output, both shaped [T, 768]."""
    mlp = GPT2MLP(intermediate_size=3072, config=GPT2Config()).eval()
    weights_path = Path(__file__).resolve().parents[1] / "weights/model.safetensors"
    with safe_open(weights_path, framework="pt", device="cpu") as weights:
        mlp.load_state_dict({
            name: weights.get_tensor(f"h.0.mlp.{name}")
            for name in mlp.state_dict()
        })

    x = torch.randn(T, 768, generator=torch.Generator().manual_seed(seed))
    return x, mlp(x)


@torch.no_grad()
def embeddings_ref(prefix="wte", T=16, seed=0):
    """Return lookup indices and PyTorch embeddings, including boundary rows."""
    weights_path = Path(__file__).resolve().parents[1] / "weights/model.safetensors"
    with safe_open(weights_path, framework="pt", device="cpu") as weights:
        weight = weights.get_tensor(f"{prefix}.weight")
    embedding = torch.nn.Embedding.from_pretrained(weight).eval()
    random_indices = torch.randint(
        weight.shape[0], (T,), generator=torch.Generator().manual_seed(seed)
    )
    indices = torch.cat((torch.tensor([0, weight.shape[0] - 1, 1, 0]), random_indices))
    return indices, embedding(indices)


def save_embeddings_ref(prefix="wte"):
    indices, output = embeddings_ref(prefix)
    fixture_path = Path(__file__).with_name(f"{prefix}_embeddings_ref.txt")
    with fixture_path.open("w") as fixture:
        fixture.write(f"{output.shape[0]} {output.shape[1]}\n")
        fixture.write(" ".join(str(index) for index in indices.tolist()) + "\n")
        for row in output.tolist():
            fixture.write(" ".join(f"{value:.9g}" for value in row) + "\n")
    print("Saved embedding reference to", fixture_path)


def save_mlp_ref():
    x, output = mlp_ref(T=4)
    fixture_path = Path(__file__).with_name("mlp_ref.txt")
    with fixture_path.open("w") as fixture:
        fixture.write(f"{x.shape[0]} {x.shape[1]}\n")
        for tensor in (x, output):
            for row in tensor.tolist():
                fixture.write(" ".join(f"{value:.9g}" for value in row) + "\n")
    print("Saved input and expected output to", fixture_path)
    print(output)
    print("Input:", x.shape, "Output:", output.shape)


if __name__ == "__main__":
    save_mlp_ref()
    save_embeddings_ref("wte")
    save_embeddings_ref("wpe")
