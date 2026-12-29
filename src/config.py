import torch

# Device configuration
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

# Model configuration
batch_size = 32
block_size = 128
n_embd = 128
n_head = 4
n_layer = 4
dropout = 0.1

# Training configuration
learning_rate = 3e-4
max_iters = 5000
eval_interval = 500

if __name__ == "__main__":
    print("Using device:", device)