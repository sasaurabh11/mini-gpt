import argparse
import math
import time
from pathlib import Path

import torch

from src import config_hindi as cfg
from src.dataset import get_batch
from src.hindi_text import SEPARATOR
from src.model import GPTLanguageModel
from src.tokenizer import CharacterTokenizer


parser = argparse.ArgumentParser()

parser.add_argument(
    "stage",
    choices=["pretrain", "finetune"]
)

parser.add_argument(
    "--max-iters",
    type=int,
    help="override the step count (e.g. 50 for a quick test)"
)

args = parser.parse_args()

stage = getattr(cfg, args.stage)

max_iters = args.max_iters or stage["max_iters"]

device = cfg.device

torch.manual_seed(42)

print(f"Stage: {args.stage}, device: {device}")


# ---------------------------------
# 1. Vocabulary
# ---------------------------------
# Both stages must use the same characters -> ids mapping.
# Stage 1 builds it from stories AND jokes and saves it in
# its checkpoint; stage 2 reads it back from there.

if args.stage == "pretrain":

    vocabulary = sorted(
        set(Path(stage["data_path"]).read_text(encoding="utf-8"))
        | set(Path(cfg.jokes_path).read_text(encoding="utf-8"))
    )

    pretrained = None

else:

    pretrained = torch.load(
        cfg.pretrain_checkpoint,
        map_location=device,
        weights_only=True
    )

    vocabulary = pretrained["vocabulary"]

tokenizer = CharacterTokenizer("".join(vocabulary))

print("Vocabulary size:", tokenizer.vocab_size)


# ---------------------------------
# 2. Load data, split by whole items
# ---------------------------------
# Split on joke / story boundaries so no validation joke is
# half in the training set.

text = Path(stage["data_path"]).read_text(encoding="utf-8")

items = [item for item in text.split(SEPARATOR) if item]

n_val = max(1, int(len(items) * cfg.val_fraction))


def encode_items(part):

    return torch.tensor(
        tokenizer.encode(SEPARATOR.join(part) + SEPARATOR),
        dtype=torch.long
    )


train_data = encode_items(items[:-n_val])
val_data = encode_items(items[-n_val:])

print(
    f"Items: {len(items) - n_val} train, {n_val} val | "
    f"characters: {len(train_data):,} train, {len(val_data):,} val"
)


# ---------------------------------
# 3. Model
# ---------------------------------

if pretrained is None:

    model_config = {
        "vocab_size": tokenizer.vocab_size,
        "block_size": cfg.block_size,
        "n_embd": cfg.n_embd,
        "n_head": cfg.n_head,
        "n_layer": cfg.n_layer,
        "dropout": stage["dropout"]
    }

else:

    # Same architecture as stage 1, only dropout changes
    model_config = {
        **pretrained["model_config"],
        "dropout": stage["dropout"]
    }

model = GPTLanguageModel(**model_config).to(device)

if pretrained is not None:

    model.load_state_dict(pretrained["model_state_dict"])

    print(
        "Loaded stage 1 weights (val loss "
        f"{pretrained['val_loss']:.4f})"
    )

print(
    "Total parameters:",
    sum(p.numel() for p in model.parameters())
)


# ---------------------------------
# 4. Optimizer and learning rate schedule
# ---------------------------------
# Short warm-up, then cosine decay to 10% of the peak.

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=stage["learning_rate"]
)


def get_lr(step):

    peak = stage["learning_rate"]
    warmup = stage["warmup_iters"]

    if step < warmup:
        return peak * (step + 1) / warmup

    progress = (step - warmup) / max(1, max_iters - warmup)

    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


# ---------------------------------
# 5. Evaluation and checkpoint
# ---------------------------------

@torch.no_grad()
def estimate_loss():

    results = {}

    model.eval()

    for split, dataset in [("train", train_data), ("val", val_data)]:

        losses = []

        for _ in range(cfg.eval_iters):

            x, y = get_batch(dataset, cfg.batch_size, cfg.block_size)

            _, loss = model(x.to(device), y.to(device))

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()

    return results


def save_checkpoint(step, val_loss):

    path = Path(stage["checkpoint_path"])

    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": model_config,
        "vocabulary": vocabulary,
        "stage": args.stage,
        "step": step,
        "val_loss": val_loss
    }, path)


# ---------------------------------
# 6. Training loop
# ---------------------------------

best_val_loss = float("inf")
evals_without_improvement = 0

start_time = time.time()

model.train()

for step in range(max_iters + 1):

    if step % stage["eval_interval"] == 0 or step == max_iters:

        losses = estimate_loss()

        elapsed = time.time() - start_time

        marker = ""

        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]
            evals_without_improvement = 0

            save_checkpoint(step, best_val_loss)

            marker = "  (saved)"

        else:

            evals_without_improvement += 1

        print(
            f"Step {step}: "
            f"train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}, "
            f"{elapsed / 60:.1f} min{marker}",
            flush=True
        )

        patience = stage["patience"]

        if patience and evals_without_improvement >= patience:

            print(
                f"Validation loss has not improved for {patience} "
                "evaluations: stopping early"
            )

            break

    if step == max_iters:
        break

    for group in optimizer.param_groups:
        group["lr"] = get_lr(step)

    x, y = get_batch(train_data, cfg.batch_size, cfg.block_size)

    optimizer.zero_grad(set_to_none=True)

    _, loss = model(x.to(device), y.to(device))

    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    optimizer.step()

print("Best validation loss:", round(best_val_loss, 4))

print(
    "Training time:",
    round((time.time() - start_time) / 60, 1),
    "minutes"
)


# ---------------------------------
# 7. Sample from the best checkpoint
# ---------------------------------

checkpoint = torch.load(
    stage["checkpoint_path"],
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

context = torch.tensor(
    [tokenizer.encode(SEPARATOR + stage["sample_prompt"])],
    dtype=torch.long,
    device=device
)

generated = model.generate(
    context,
    max_new_tokens=400,
    temperature=0.8,
    top_k=30
)

print("\nSample:\n")

print(tokenizer.decode(generated[0].tolist()).strip())
