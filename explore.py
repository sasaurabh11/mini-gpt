from pathlib import Path

text = Path("data/input.txt").read_text(
    encoding="utf-8"
)

# print("Dataset length:", len(text))
# print("Unique characters:", len(set(text)))

# print("\nSample text:")
# print(text[:500])

# print("\nVocabulary:")
# print(sorted(set(text)))

# configure training device --------------

import torch

if torch.cuda.is_available():
    device = "cuda"

elif torch.backends.mps.is_available():
    device = "mps"

else:
    device = "cpu"

# print("Using device:", device)

# testing tokenizer part -------------

from src.tokenizer import CharacterTokenizer

with open("data/input.txt", encoding="utf-8") as f:
    text = f.read()

tokenizer = CharacterTokenizer(text)

tokens = tokenizer.encode("Hello world")

# print("Vocabulary size:", tokenizer.vocab_size)
# print("Encoded:", tokens)
# print("Decoded:", tokenizer.decode(tokens))

assert tokenizer.decode(tokens) == "Hello world"

# converting the dataset into a tensor for training -------------
import torch

data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

# print(data.shape)
# print(data[:20])

n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]


# testing the get_batch function --------------

from src.dataset import get_batch

x, y = get_batch(
    train_data,
    batch_size=4,
    block_size=8
)

# print(x.shape)
# print(y.shape)

# print(x)
# print(y)

# testing the BigramLanguageModel --------------

from src.bigram import BigramLanguageModel

torch.manual_seed(42)

model = BigramLanguageModel(
    tokenizer.vocab_size
)

logits, loss = model(x, y)

# print("Logits shape:", logits.shape)
# print("Loss:", loss.item())

# print(
#     "Total parameters:",
#     sum(p.numel() for p in model.parameters())
# )

# testing the generate function --------------

context = torch.zeros(
    (1, 1),
    dtype=torch.long
)

generated = model.generate(
    context,
    max_new_tokens=200
)

# print(tokenizer.decode(
#     generated[0].tolist()
# ))

# testing the GPTEmbeddings module --------------

from src.embeddings import GPTEmbeddings

embedding_model = GPTEmbeddings(
    vocab_size=tokenizer.vocab_size,
    block_size=128,
    n_embd=128
)

output = embedding_model(x)

# print("Input shape:", x.shape)
# print("Embedding shape:", output.shape)

# print("First token embedding:")
# print(output[0, 0])

# print(
#     "Embedding parameters:",
#     sum(
#         p.numel()
#         for p in embedding_model.parameters()
#     )
# )

# testing the GPTLanguageModel --------------
from src.model import GPTLanguageModel

gpt = GPTLanguageModel(
    vocab_size=tokenizer.vocab_size,
    block_size=128,
    n_embd=128,
    n_head=4,
    n_layer=4
)

logits, loss = gpt(x, y)

# print("GPT logits shape:", logits.shape)
# print("GPT loss:", loss.item())

# print(
#     "GPT parameters:",
#     sum(p.numel() for p in gpt.parameters())
# )

# testing the AttentionHead module --------------

from src.attention import AttentionHead

attention_head = AttentionHead(
    n_embd=128,
    head_size=32,
    block_size=128
)

# Generate token + positional embeddings
emb = embedding_model(x)

# Apply self-attention
attention_output = attention_head(emb)

# print("Embedding shape:", emb.shape)

# print(
#     "Attention output shape:",
#     attention_output.shape
# )

# print(
#     "Attention parameters:",
#     sum(
#         p.numel()
#         for p in attention_head.parameters()
#     )
# )

with torch.no_grad():

    original = emb.clone()
    modified = emb.clone()

    # Change the final token's embedding
    modified[:, -1, :] += 100

    out1 = attention_head(original)
    out2 = attention_head(modified)

    # Earlier tokens should remain unaffected
    # assert torch.allclose(
    #     out1[:, :-1, :],
    #     out2[:, :-1, :],
    #     atol=1e-5
    # )

    # print("Causal masking test passed!")

# testing the TransformerBlock module --------------

from src.transformer import TransformerBlock

block = TransformerBlock(
    n_embd=128,
    n_head=4,
    block_size=128,
    dropout=0.1
)

emb = embedding_model(x)

output = block(emb)

print("Block input:", emb.shape)
print("Block output:", output.shape)

print(
    "Block parameters:",
    sum(p.numel() for p in block.parameters())
)