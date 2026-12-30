from src.hindi_text import SEPARATOR, clean_text, is_allowed
from src.tokenizer import CharacterTokenizer


# ड़ typed as one character and as ड + nukta must become the same text
one_char = "\u095c"
two_chars = "\u0921\u093c"

assert clean_text("पेड" + "\u093c") == clean_text("पे" + one_char)
assert clean_text(one_char) == two_chars

# Curly quotes, extra spaces and blank lines are cleaned
assert clean_text("पति:  ‘हाँ’  \n\n पत्नी: “ना” ") == "पति: 'हाँ'\nपत्नी: \"ना\""

# A cleaned item never contains the separator
assert SEPARATOR not in clean_text("पहली लाइन\n\n\nदूसरी लाइन")

# Only Devanagari, digits and basic punctuation are allowed
assert is_allowed("टीचर: 2 + 2?") is False      # '+' is not allowed
assert is_allowed("टीचर: बताओ, 25% कितना है?")
assert not is_allowed("Teacher: hello")
assert not is_allowed("पति: 😂")
assert not is_allowed("")

# Character tokenizer round trip on Hindi text
text = clean_text("पत्नी: तुम मुझे घुमाने ले चलो।\nपति: कहाँ?")

tokenizer = CharacterTokenizer(text)

assert tokenizer.decode(tokenizer.encode(text)) == text

print("All Hindi tests passed!")
