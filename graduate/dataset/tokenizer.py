import json
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence


class FormulaTokenizer:
    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"

    def __init__(self, token_to_id: dict[str, int]):
        self.token_to_id = token_to_id
        self.id_to_token = {v: k for k, v in token_to_id.items()}

        self.pad_id = self.token_to_id[self.PAD]
        self.bos_id = self.token_to_id[self.BOS]
        self.eos_id = self.token_to_id[self.EOS]
        self.unk_id = self.token_to_id[self.UNK]

    @classmethod
    def build_from_formulas(
        cls,
        formulas: Sequence[str],
        min_freq: int = 1,
        max_size: int | None = None,
    ) -> "FormulaTokenizer":
        counter: Counter[str] = Counter()
        for text in formulas:
            counter.update(cls.tokenize(text))

        vocab = [cls.PAD, cls.BOS, cls.EOS, cls.UNK]
        for token, freq in counter.most_common():
            if freq < min_freq:
                continue
            if token in vocab:
                continue
            vocab.append(token)
            if max_size is not None and len(vocab) >= max_size:
                break

        token_to_id = {token: idx for idx, token in enumerate(vocab)}
        return cls(token_to_id)

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return text.strip().split()

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = [self.token_to_id.get(t, self.unk_id) for t in self.tokenize(text)]
        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: Iterable[int], remove_special_tokens: bool = True) -> str:
        tokens: List[str] = []
        for idx in ids:
            token = self.id_to_token.get(int(idx), self.UNK)
            if remove_special_tokens and token in {self.PAD, self.BOS}:
                continue
            if remove_special_tokens and token == self.EOS:
                break
            tokens.append(token)
        return " ".join(tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.token_to_id, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "FormulaTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            token_to_id = json.load(f)
        return cls(token_to_id)
