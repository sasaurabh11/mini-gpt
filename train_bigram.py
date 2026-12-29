from pathlib import Path

import torch

from src.tokenizer import CharacterTokenizer
from src.dataset import get_batch
from src.bigram import BigramLanguageModel
from src.config import device


torch.manual_seed(42)

# Hyperparameters
batch_size = 32
block_size = 8
learning_rate = 1e-2
max_iters = 5000
eval_interval = 500

# Load dataset
text = Path("data/input.txt").read_text(
    encoding="utf-8"
)

# Tokenization
tokenizer = CharacterTokenizer(text)

data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

# Train-validation split
n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]

# Initialize model
model = BigramLanguageModel(
    tokenizer.vocab_size
).to(device)

# Initialize optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

# Training loop
for step in range(max_iters):

    # Get training batch
    x, y = get_batch(
        train_data,
        batch_size,
        block_size
    )

    x = x.to(device)
    y = y.to(device)

    # Clear previous gradients
    optimizer.zero_grad()

    # Forward pass
    logits, loss = model(x, y)

    # Backpropagation
    loss.backward()

    # Update model parameters
    optimizer.step()

    if step % eval_interval == 0:
        print(
            f"Step {step}, "
            f"Loss: {loss.item():.4f}"
        )

# Evaluate the model on the validation set
model.eval()

losses = []

with torch.no_grad():

    for _ in range(100):

        x, y = get_batch(
            val_data,
            batch_size,
            block_size
        )

        x = x.to(device)
        y = y.to(device)

        _, loss = model(x, y)

        losses.append(loss.item())

print(
    "Validation loss:",
    sum(losses) / len(losses)
)

# Generate text after training
model.eval()

context = torch.zeros(
    (1, 1),
    dtype=torch.long,
    device=device
)

generated = model.generate(
    context,
    max_new_tokens=500
)

print("\nGenerated text:\n")

print(tokenizer.decode(
    generated[0].tolist()
))