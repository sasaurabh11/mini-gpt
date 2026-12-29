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

print(data.shape)
print(data[:20])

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

print("Logits shape:", logits.shape)
print("Loss:", loss.item())

print(
    "Total parameters:",
    sum(p.numel() for p in model.parameters())
)

# testing the generate function --------------

context = torch.zeros(
    (1, 1),
    dtype=torch.long
)

generated = model.generate(
    context,
    max_new_tokens=200
)

print(tokenizer.decode(
    generated[0].tolist()
))