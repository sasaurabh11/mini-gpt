from src.config import device  # noqa: F401  (same cuda / mps / cpu choice)


block_size = 256
n_embd = 256
n_head = 4
n_layer = 6

# Training (both stages)
batch_size = 32
eval_iters = 50
val_fraction = 0.1   # last 10% of jokes / stories

pretrain = {
    "data_path": "data/hindi/stories.txt",
    "checkpoint_path": "checkpoints/hindi_pretrain.pt",
    "max_iters": 4000,
    "learning_rate": 6e-4,
    "warmup_iters": 100,
    "dropout": 0.1,
    "eval_interval": 250,
    "patience": None,          # no early stopping
    "sample_prompt": "एक दिन",
}

finetune = {
    "data_path": "data/hindi/jokes.txt",
    "checkpoint_path": "checkpoints/hindi_jokes.pt",
    "max_iters": 1500,
    "learning_rate": 1e-4,
    "warmup_iters": 50,
    "dropout": 0.2,
    "eval_interval": 50,
    "patience": 6,             # evaluations without improvement
    "sample_prompt": "पति:",
}

# Other files the stages need
jokes_path = finetune["data_path"]
pretrain_checkpoint = pretrain["checkpoint_path"]
