import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionHead(nn.Module):

    def __init__(self, n_embd, head_size, block_size):
        super().__init__()

        self.query = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.key = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.value = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.head_size = head_size

        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(block_size, block_size)
            )
        )

    def forward(self, x):

        B, T, C = x.shape

        # Generate Query, Key and Value
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Calculate scaled attention scores
        scores = q @ k.transpose(-2, -1)
        scores = scores * self.head_size ** -0.5

        # Apply causal masking
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        # Convert scores into probabilities
        weights = F.softmax(scores, dim=-1)

        # Aggregate information
        out = weights @ v

        return out