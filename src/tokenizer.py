"""
Minimal whitespace/word-level tokenizer.

This is NOT sarvam-1 or any morpheme-aware tokenizer from the earlier
sessions (Shuddhi/Mishran) -- pulling those in would require a network
fetch to HuggingFace, which is outside this sandbox's allowed egress and
would break one-command reproducibility. For a loss-harness demo where the
thing under test is the shift/mask/perplexity/memory machinery -- not
tokenization quality -- a small closed vocabulary built directly from the
toy corpus is the honest choice, not a shortcut.

Special tokens:
    <pad>  index 0 -- padding, must be masked out of every loss
    <bos>  index 1 -- beginning of sequence
    <eos>  index 2 -- end of sequence / document boundary marker
    <unk>  index 3 -- unseen token at inference time (not needed for train,
                       kept for completeness)
"""
from __future__ import annotations
from typing import List

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]


class Tokenizer:
    def __init__(self, documents: List[str]):
        vocab = list(SPECIALS)
        seen = set(vocab)
        for doc in documents:
            for tok in doc.strip().split():
                if tok not in seen:
                    seen.add(tok)
                    vocab.append(tok)
        self.itos = vocab
        self.stoi = {t: i for i, t in enumerate(vocab)}
        self.pad_id = self.stoi[PAD]
        self.bos_id = self.stoi[BOS]
        self.eos_id = self.stoi[EOS]
        self.unk_id = self.stoi[UNK]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        for tok in text.strip().split():
            ids.append(self.stoi.get(tok, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids) -> List[str]:
        return [self.itos[i] for i in ids]

    def pad_batch(self, sequences: List[List[int]], max_len: int | None = None):
        """Right-pad a list of variable-length id sequences to a rectangular
        batch. Returns (tokens[int32 B,T], pad_mask[bool B,T] where True =
        real token, False = padding)."""
        import numpy as np
        if max_len is None:
            max_len = max(len(s) for s in sequences)
        B = len(sequences)
        tokens = np.full((B, max_len), self.pad_id, dtype=np.int64)
        mask = np.zeros((B, max_len), dtype=bool)
        for i, s in enumerate(sequences):
            L = min(len(s), max_len)
            tokens[i, :L] = s[:L]
            mask[i, :L] = True
        return tokens, mask
