import torch


class SimpleTokenizer:
    """Whitespace tokenizer with a fixed vocabulary and special tokens.

    Designed to be embedded inside a text encoder so the encoder's forward()
    can accept raw strings directly.
    """

    PAD_ID, UNK_ID, CLS_ID, SEP_ID = 0, 1, 2, 3
    _SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]

    def __init__(self, vocab: list[str], max_length: int = 16) -> None:
        self.max_length = max_length
        all_tokens = self._SPECIAL + [t for t in vocab if t not in self._SPECIAL]
        self.token2id: dict[str, int] = {tok: i for i, tok in enumerate(all_tokens)}
        self.vocab_size = len(all_tokens)

    def encode(self, text: str) -> list[int]:
        ids = [self.CLS_ID]
        for word in text.lower().split():
            ids.append(self.token2id.get(word, self.UNK_ID))
        ids.append(self.SEP_ID)
        ids = ids[: self.max_length]
        ids += [self.PAD_ID] * (self.max_length - len(ids))
        return ids

    def __call__(self, texts: list[str], device: torch.device | None = None) -> torch.Tensor:
        tokens = torch.tensor([self.encode(t) for t in texts], dtype=torch.long)
        return tokens.to(device) if device is not None else tokens
