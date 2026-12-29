import torch
import torch.nn as nn


class GPTEmbeddings(nn.Module):

    def __init__(self, vocab_size, block_size, n_embd):
        super().__init__()

        self.token_embedding_table = nn.Embedding(
            vocab_size,
            n_embd
        )

        self.position_embedding_table = nn.Embedding(
            block_size,
            n_embd
        )

    def forward(self, idx):

        B, T = idx.shape

        # Token embeddings
        tok_emb = self.token_embedding_table(idx)

        # Position IDs
        positions = torch.arange(
            T,
            device=idx.device
        )

        # Positional embeddings
        pos_emb = self.position_embedding_table(
            positions
        )

        # Combine both embeddings
        x = tok_emb + pos_emb

        return x