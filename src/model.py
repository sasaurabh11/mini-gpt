import torch
import torch.nn as nn
import torch.nn.functional as F

from src.embeddings import GPTEmbeddings


class GPTLanguageModel(nn.Module):

    def __init__(self, vocab_size, block_size, n_embd):
        super().__init__()

        self.block_size = block_size

        self.embeddings = GPTEmbeddings(
            vocab_size,
            block_size,
            n_embd
        )

        self.lm_head = nn.Linear(
            n_embd,
            vocab_size
        )

    def forward(self, idx, targets=None):

        # Token + positional embeddings
        x = self.embeddings(idx)

        # Transformer blocks will be added here

        # Convert hidden representations into logits
        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, C),
                targets.reshape(B * T)
            )

        return logits, loss