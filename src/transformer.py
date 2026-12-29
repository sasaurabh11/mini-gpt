import torch.nn as nn

from src.attention import MultiHeadAttention
from src.feed_forward import FeedForward


class TransformerBlock(nn.Module):

    def __init__(
        self, n_embd, n_head,
        block_size, dropout=0.1
    ):
        super().__init__()

        self.sa = MultiHeadAttention(
            n_embd,
            n_head,
            block_size,
            dropout
        )

        self.ffwd = FeedForward(
            n_embd,
            dropout
        )

        self.ln1 = nn.LayerNorm(n_embd)

        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        # Attention + residual connection
        x = x + self.sa(self.ln1(x))

        # Feed-forward + residual connection
        x = x + self.ffwd(self.ln2(x))

        return x