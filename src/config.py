import torch


if torch.cuda.is_available():
    device = "cuda"

elif torch.backends.mps.is_available():
    device = "mps"

else:
    device = "cpu"


# Architecture
block_size = 128
n_embd = 128
n_head = 4
n_layer = 4
dropout = 0.1

# Training
batch_size = 32
learning_rate = 3e-4
max_iters = 5000
eval_interval = 500
eval_iters = 100

# Checkpoint
checkpoint_path = "checkpoints/gpt.pt"