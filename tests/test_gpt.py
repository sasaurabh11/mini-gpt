import torch

from src.model import GPTLanguageModel


model = GPTLanguageModel(
    vocab_size=65,
    block_size=128,
    n_embd=128,
    n_head=4,
    n_layer=4,
    dropout=0.1
)

model.eval()

x = torch.randint(0, 65, (4, 8))
y = torch.randint(0, 65, (4, 8))

logits, loss = model(x, y)

print("Input shape:", x.shape)
print("Output shape:", logits.shape)
print("Loss:", loss.item())

print(
    "Total parameters:",
    sum(p.numel() for p in model.parameters())
)

assert logits.shape == (4, 8, 65)

# Verify causal masking across the complete GPT
with torch.no_grad():

    modified = x.clone()

    modified[:, -1] = (
        modified[:, -1] + 1
    ) % 65

    out1, _ = model(x)
    out2, _ = model(modified)

    assert torch.allclose(
        out1[:, :-1, :],
        out2[:, :-1, :],
        atol=1e-5
    )

print("All tests passed!")