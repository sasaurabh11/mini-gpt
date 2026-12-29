from pathlib import Path
import time

import torch

from src.tokenizer import CharacterTokenizer
from src.dataset import get_batch
from src.model import GPTLanguageModel

from src.config import (
    device,
    batch_size,
    block_size,
    n_embd,
    n_head,
    n_layer,
    dropout,
    learning_rate,
    max_iters,
    eval_interval,
    eval_iters,
    checkpoint_path
)


torch.manual_seed(42)

print("Training device:", device)


# ---------------------------------
# 1. Load and tokenize the dataset
# ---------------------------------

text = Path("data/input.txt").read_text(
    encoding="utf-8"
)

tokenizer = CharacterTokenizer(text)

vocab_size = tokenizer.vocab_size

data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]


# ---------------------------------
# 2. Initialize the model
# ---------------------------------

model_config = {
    "vocab_size": vocab_size,
    "block_size": block_size,
    "n_embd": n_embd,
    "n_head": n_head,
    "n_layer": n_layer,
    "dropout": dropout
}

model = GPTLanguageModel(
    **model_config
).to(device)

print(
    "Total parameters:",
    sum(p.numel() for p in model.parameters())
)


# ---------------------------------
# 3. Initialize optimizer
# ---------------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# ---------------------------------
# 4. Evaluation function
# ---------------------------------

@torch.no_grad()
def estimate_loss():

    results = {}

    model.eval()

    for split in ["train", "val"]:

        dataset = (
            train_data
            if split == "train"
            else val_data
        )

        losses = []

        for _ in range(eval_iters):

            x, y = get_batch(
                dataset,
                batch_size,
                block_size
            )

            x = x.to(device)
            y = y.to(device)

            _, loss = model(x, y)

            losses.append(loss.item())

        results[split] = (
            sum(losses) / len(losses)
        )

    model.train()

    return results


# ---------------------------------
# 5. Save checkpoint function
# ---------------------------------

def save_checkpoint(step, val_loss):

    Path(checkpoint_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save({

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "model_config": model_config,

        "vocabulary": sorted(set(text)),

        "step": step,

        "val_loss": val_loss

    }, checkpoint_path)


# ---------------------------------
# 6. Training loop
# ---------------------------------

best_val_loss = float("inf")

start_time = time.time()

model.train()

for step in range(max_iters):

    if step % eval_interval == 0:

        losses = estimate_loss()

        print(
            f"Step {step}: "
            f"Train loss {losses['train']:.4f}, "
            f"Val loss {losses['val']:.4f}"
        )

        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]

            save_checkpoint(
                step,
                best_val_loss
            )

    # Generate training batch
    x, y = get_batch(
        train_data,
        batch_size,
        block_size
    )

    x = x.to(device)
    y = y.to(device)

    # Reset gradients
    optimizer.zero_grad(set_to_none=True)

    # Forward pass
    logits, loss = model(x, y)

    # Backpropagation
    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    # Update weights
    optimizer.step()


# ---------------------------------
# 7. Final evaluation
# ---------------------------------

losses = estimate_loss()

print(
    f"Final train loss: {losses['train']:.4f}"
)

print(
    f"Final val loss: {losses['val']:.4f}"
)

if losses["val"] < best_val_loss:

    best_val_loss = losses["val"]

    save_checkpoint(
        max_iters,
        best_val_loss
    )

print("Best validation loss:", best_val_loss)

print(
    "Training time:",
    round(time.time() - start_time, 2),
    "seconds"
)


# ---------------------------------
# 8. Load best checkpoint
# ---------------------------------

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# ---------------------------------
# 9. Generate text
# ---------------------------------

context = torch.tensor(
    [tokenizer.encode("First Citizen:")],
    dtype=torch.long,
    device=device
)

generated = model.generate(
    context,
    max_new_tokens=500,
    temperature=0.8,
    top_k=30
)

print("\nGenerated text:\n")

print(
    tokenizer.decode(
        generated[0].tolist()
    )
)