"""Lightweight, dependency-free tokenizer and vocabulary for commit messages."""
from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

PAD, UNK = "<pad>", "<unk>"

_ISSUE = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b")          # HBASE-1234
_URL = re.compile(r"https?://\S+")
_SHA = re.compile(r"\b[0-9a-f]{7,40}\b")
_NUM = re.compile(r"\b\d+\b")
_EMAIL = re.compile(r"\S+@\S+")
_SIGNOFF = re.compile(r"^(signed-off-by|co-authored-by|reviewed-by|change-id|git-svn-id):.*$",
                      re.IGNORECASE | re.MULTILINE)
_TOKEN = re.compile(r"<[a-z]+>|[a-z_][a-z0-9_]*|[!?#]")


def normalize(message: str) -> str:
    """Replace identifiers that carry no generalisable signal with placeholders."""
    text = _SIGNOFF.sub(" ", message or "")
    text = _URL.sub(" <url> ", text)
    text = _EMAIL.sub(" <email> ", text)
    text = _ISSUE.sub(" <issue> ", text)
    text = text.lower()
    text = _SHA.sub(" <sha> ", text)
    text = _NUM.sub(" <num> ", text)
    return text


def split_identifiers(token: str) -> list[str]:
    parts = [p for p in token.split("_") if p]
    return parts or [token]


def tokenize(message: str) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN.findall(normalize(message)):
        out.extend(split_identifiers(tok) if not tok.startswith("<") else [tok])
    return out


class Vocab:
    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {t: i for i, t in enumerate(itos)}

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 3, max_size: int = 20000) -> Vocab:
        counter: Counter[str] = Counter()
        for t in texts:
            counter.update(tokenize(t))
        words = [w for w, c in counter.most_common(max_size) if c >= min_freq]
        return cls([PAD, UNK, *words])

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(t, 1) for t in tokenize(text)][:max_len]
        return ids + [0] * (max_len - len(ids))

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.itos[i] for i in ids if i != 0]

    def __len__(self) -> int:
        return len(self.itos)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.itos), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))
