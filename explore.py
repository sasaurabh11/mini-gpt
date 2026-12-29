from pathlib import Path

text = Path("data/input.txt").read_text(
    encoding="utf-8"
)

print("Dataset length:", len(text))
print("Unique characters:", len(set(text)))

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

print("Using device:", device)

# testing tokenizer part -------------

from src.tokenizer import CharacterTokenizer

with open("data/input.txt", encoding="utf-8") as f:
    text = f.read()

tokenizer = CharacterTokenizer(text)

tokens = tokenizer.encode("Hello world")

print("Vocabulary size:", tokenizer.vocab_size)
print("Encoded:", tokens)
print("Decoded:", tokenizer.decode(tokens))

assert tokenizer.decode(tokens) == "Hello world"