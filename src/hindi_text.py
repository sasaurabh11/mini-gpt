import unicodedata

DEVANAGARI = {
    chr(code) for code in range(0x0900, 0x0980)
}

ALLOWED_CHARS = (
    DEVANAGARI
    | set("0123456789")
    | set(" \n.,?!:;'\"-()%")
)

# Blank line between two jokes (or two stories)
SEPARATOR = "\n\n"

REPLACEMENTS = {
    "\u2018": "'",   # ‘
    "\u2019": "'",   # ’
    "\u201c": '"',   # “
    "\u201d": '"',   # ”
    "\u2013": "-",   # –
    "\u2014": "-",   # —
    "\u2026": "...", # …
    "\u00a0": " ",   # non-breaking space
    "\u200b": "",    # zero-width space
}


def clean_text(text):
    text = unicodedata.normalize("NFC", text)

    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)

    lines = [
        " ".join(line.split())
        for line in text.split("\n")
    ]

    # No blank lines inside one item: a blank line
    # is the separator between items
    lines = [line for line in lines if line]

    return "\n".join(lines)


def is_allowed(text):

    return bool(text) and set(text) <= ALLOWED_CHARS
