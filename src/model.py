import torch
import torch.nn as nn
import torch.nn.functional as F

from src.embeddings import GPTEmbeddings
from src.transformer import TransformerBlock


class GPTLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        block_size,
        n_embd,
        n_head,
        n_layer,
        dropout=0.1
    ):
        super().__init__()

        self.block_size = block_size

        self.embeddings = GPTEmbeddings(
            vocab_size,
            block_size,
            n_embd
        )

        self.blocks = nn.Sequential(*[

            TransformerBlock(
                n_embd,
                n_head,
                block_size,
                dropout
            )

            for _ in range(n_layer)

        ])

        self.ln_f = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(
            n_embd,
            vocab_size
        )

        # Initialize model weights
        self.apply(self._init_weights)

    def _init_weights(self, module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:

                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, idx, targets=None):

        # Token + positional embeddings
        x = self.embeddings(idx)

        # Transformer blocks
        x = self.blocks(x)

        # Final layer normalization
        x = self.ln_f(x)

        # Language model head
        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, C),
                targets.reshape(B * T)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None
    ):

        if temperature <= 0:
            raise ValueError(
                "Temperature must be positive"
            )

        for _ in range(max_new_tokens):

            # Keep only the supported context
            idx_cond = idx[:, -self.block_size:]

            logits, _ = self(idx_cond)

            # Last token prediction
            logits = logits[:, -1, :]

            # Temperature scaling
            logits = logits / temperature

            # Optional top-k filtering
            if top_k is not None:

                k = min(
                    top_k,
                    logits.size(-1)
                )

                values, _ = torch.topk(logits, k)

                logits = logits.masked_fill(
                    logits < values[:, [-1]],
                    float("-inf")
                )

            probs = F.softmax(logits, dim=-1)

            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            idx = torch.cat(
                (idx, idx_next),
                dim=1
            )

        return idx