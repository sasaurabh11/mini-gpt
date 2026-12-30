import argparse
from pathlib import Path

import torch

from src import config_hindi as cfg
from src.hindi_text import SEPARATOR, clean_text
from src.model import GPTLanguageModel
from src.tokenizer import CharacterTokenizer


parser = argparse.ArgumentParser()
parser.add_argument("--prompt", default="", help="how the joke starts, e.g. 'पति:'")
parser.add_argument("--num", type=int, default=5, help="jokes per prompt")
parser.add_argument("--temperature", type=float, default=0.8)
parser.add_argument("--top-k", type=int, default=30)
parser.add_argument("--max-chars", type=int, default=300)
parser.add_argument("--interactive", action="store_true")
parser.add_argument("--checkpoint", default=cfg.finetune["checkpoint_path"])
args = parser.parse_args()

device = cfg.device


# Load model and tokenizer from the checkpoint

checkpoint = torch.load(
    args.checkpoint,
    map_location=device,
    weights_only=True
)

tokenizer = CharacterTokenizer("".join(checkpoint["vocabulary"]))

model = GPTLanguageModel(**checkpoint["model_config"]).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print(
    f"Loaded {args.checkpoint} "
    f"(step {checkpoint['step']}, val loss {checkpoint['val_loss']:.4f})"
)


# Training jokes, to flag output the model copied word for word

jokes_file = Path(cfg.jokes_path)

training_jokes = (
    set(jokes_file.read_text(encoding="utf-8").split(SEPARATOR))
    if jokes_file.exists()
    else set()
)


def generate_jokes(prompt, num):

    # Same normalisation as the training text
    prompt = clean_text(prompt)

    unknown = set(prompt) - set(tokenizer.stoi)

    if unknown:
        print("Prompt has characters the model never saw:", " ".join(sorted(unknown)))
        return []

    # Start after a blank line = "a new joke starts here".
    # One row per joke, so all jokes are generated together.
    start = tokenizer.encode(SEPARATOR + prompt)

    context = torch.tensor(
        [start] * num,
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        context,
        max_new_tokens=args.max_chars,
        temperature=args.temperature,
        top_k=args.top_k
    )

    jokes = []

    for row in generated.tolist():

        text = tokenizer.decode(row)[len(SEPARATOR):]

        # The next blank line is where the model ended the joke
        jokes.append(text.split(SEPARATOR)[0].strip())

    return jokes


def show(prompt):

    for i, joke in enumerate(generate_jokes(prompt, args.num), start=1):

        copied = "  [copied from training data]" if joke in training_jokes else ""

        print(f"\n--- Joke {i}{copied}\n{joke}")


if not args.interactive:

    show(args.prompt)

else:

    print("Type how a joke starts (e.g. पति: or टीचर:), Enter for any, 'exit' to quit")

    while True:

        prompt = input("\nPrompt: ")

        if prompt.strip().lower() == "exit":
            break

        show(prompt)
