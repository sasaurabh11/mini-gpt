import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionHead(nn.Module):

    def __init__(
        self, n_embd, head_size,
        block_size, dropout=0.1
    ):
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

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = q @ k.transpose(-2, -1)

        scores = scores * self.head_size ** -0.5

        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        weights = self.dropout(weights)

        out = weights @ v

        return out


class MultiHeadAttention(nn.Module):

    def __init__(
        self, n_embd, n_head,
        block_size, dropout=0.1
    ):
        super().__init__()

        assert n_embd % n_head == 0

        head_size = n_embd // n_head

        self.heads = nn.ModuleList([
            AttentionHead(
                n_embd,
                head_size,
                block_size,
                dropout
            )
            for _ in range(n_head)
        ])

        self.proj = nn.Linear(n_embd, n_embd)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        out = self.proj(out)

        out = self.dropout(out)

        return out