"""Chapter 2: a simple regex-based tokenizer with an <|unk|> fallback for
tokens outside the vocabulary built from "The Verdict"."""

import re

from utils import load_verdict

_SPLIT_PATTERN = re.compile(r'([,.:;?_!"()\']|--|\s)')
_DECODE_SPACING_PATTERN = re.compile(r'\s+([,.:;?!"()\'])')


def build_vocab(text: str) -> dict[str, int]:
    """Build a token-to-id vocabulary from `text`, plus two special tokens."""
    tokens = [tok.strip() for tok in _SPLIT_PATTERN.split(text) if tok.strip()]
    unique_tokens = sorted(set(tokens))
    unique_tokens.extend(["<|endoftext|>", "<|unk|>"])
    return {token: integer for integer, token in enumerate(unique_tokens)}


class SimpleTokenizerV1:
    """Encodes/decodes text against a fixed vocabulary; raises KeyError on
    any token that wasn't seen when the vocabulary was built."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text: str) -> list[int]:
        parts = _SPLIT_PATTERN.split(text)
        tokens = [tok.strip() for tok in parts if tok.strip()]
        return [self.str_to_int[tok] for tok in tokens]

    def decode(self, ids: list[int]) -> str:
        text = " ".join(self.int_to_str[i] for i in ids)
        return _DECODE_SPACING_PATTERN.sub(r"\1", text)


class SimpleTokenizerV2(SimpleTokenizerV1):
    """Like SimpleTokenizerV1, but maps any out-of-vocabulary token to
    <|unk|> instead of raising."""

    def encode(self, text: str) -> list[int]:
        parts = _SPLIT_PATTERN.split(text)
        tokens = [tok.strip() for tok in parts if tok.strip()]
        tokens = [tok if tok in self.str_to_int else "<|unk|>" for tok in tokens]
        return [self.str_to_int[tok] for tok in tokens]


def main() -> None:
    raw_text = load_verdict()
    vocab = build_vocab(raw_text)
    tokenizer = SimpleTokenizerV2(vocab)

    text = """"It's the last he painted, you know,"
       Mrs. Gisburn said with pardonable pride."""
    ids = tokenizer.encode(text)
    print(ids)
    print(tokenizer.decode(ids))


if __name__ == "__main__":
    main()
