import json
import random
import urllib.request
from pathlib import Path

from src.hindi_text import SEPARATOR, clean_text, is_allowed


JOKES_URL = (
    "https://raw.githubusercontent.com/Khatri-019/indian-jokes-api/"
    "3be856794650095e93d4bb99ea162c4157070cc6/jokes/hindi.json"
)

STORIES_URL = (
    "https://huggingface.co/datasets/SmallScale/Simple-Stories-Hindi/"
    "resolve/12dd1b38374202a6d4c5f2c65be772dfa31050e2/train.jsonl"
)

# Download only the start of the stories file
STORIES_BYTES = 60_000_000

OUTPUT_DIR = Path("data/hindi")


def download(url, max_bytes=None):

    headers = {}

    if max_bytes:
        headers["Range"] = f"bytes=0-{max_bytes - 1}"

    request = urllib.request.Request(url, headers=headers)

    with urllib.request.urlopen(request, timeout=120) as response:
        # read(max_bytes) also protects us if the server
        # ignores the Range header and sends the whole file
        return response.read(max_bytes) if max_bytes else response.read()


def clean_all(items):
    """Clean every item, drop the ones with unusual
    characters and drop exact duplicates."""

    kept = []
    seen = set()

    for item in items:

        item = clean_text(item)

        if not is_allowed(item) or item in seen:
            continue

        seen.add(item)
        kept.append(item)

    return kept


def write(name, items):

    path = OUTPUT_DIR / name

    path.write_text(
        SEPARATOR.join(items) + SEPARATOR,
        encoding="utf-8"
    )

    chars = sum(len(item) for item in items)

    print(f"  wrote {path}: {len(items)} items, {chars:,} characters")


# ---------------------------------
# 1. Jokes
# ---------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading jokes...")

raw_jokes = json.loads(download(JOKES_URL))

jokes = clean_all(entry["joke"] for entry in raw_jokes)

print(f"  kept {len(jokes)} of {len(raw_jokes)} jokes")

# Shuffle once (fixed seed) so the validation jokes,
# taken from the end of the file, are a random sample
random.Random(42).shuffle(jokes)

write("jokes.txt", jokes)


# ---------------------------------
# 2. Stories
# ---------------------------------

print(f"Downloading the first {STORIES_BYTES // 1_000_000} MB of stories...")

raw = download(STORIES_URL, STORIES_BYTES).decode("utf-8", errors="ignore")

# The download stops in the middle of a line: drop that last line
lines = raw.split("\n")[:-1]

stories = clean_all(json.loads(line)["text"] for line in lines)

print(f"  kept {len(stories)} of {len(lines)} stories")

write("stories.txt", stories)
