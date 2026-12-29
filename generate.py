import torch

from src.model import GPTLanguageModel
from src.tokenizer import CharacterTokenizer
from src.config import device, checkpoint_path


# Load saved checkpoint
checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

# Reconstruct tokenizer
vocabulary = checkpoint["vocabulary"]

tokenizer = CharacterTokenizer(
    "".join(vocabulary)
)

# Reconstruct model architecture
model = GPTLanguageModel(
    **checkpoint["model_config"]
).to(device)

# Load trained weights
model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Model loaded successfully")

print(
    "Validation loss:",
    checkpoint["val_loss"]
)

while True:

    prompt = input("\nEnter prompt: ")

    if prompt.lower() == "exit":
        break

    if not prompt:
        prompt = "\n"

    try:

        tokens = tokenizer.encode(prompt)

    except KeyError:

        print(
            "Prompt contains characters "
            "outside the vocabulary."
        )

        continue

    context = torch.tensor(
        [tokens],
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        context,
        max_new_tokens=500,
        temperature=0.8,
        top_k=30
    )

    output = tokenizer.decode(
        generated[0].tolist()
    )

    print("\nGenerated text:\n")

    print(output)