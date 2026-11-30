from __future__ import annotations
import re
from collections import Counter
from typing import Iterable
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

PAD_TOKEN, UNK_TOKEN = "<PAD>", "<UNK>"
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(str(text).lower())


def build_vocab(
    texts: Iterable[str], max_vocab: int = 60000, min_freq: int = 2
) -> dict[str, int]:
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, count in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        if count >= min_freq and len(vocab) < max_vocab and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode_texts(
    texts: Iterable[str], vocab: dict[str, int], max_length: int = 128
) -> np.ndarray:
    arr = np.zeros((len(texts), max_length), dtype=np.int32)
    unk = vocab[UNK_TOKEN]
    for i, text in enumerate(texts):
        ids = [vocab.get(t, unk) for t in tokenize(text)[:max_length]]
        if ids:
            arr[i, : len(ids)] = ids
    return arr


class ReviewDataset(Dataset):
    def __init__(self, x, y=None):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        tokens = torch.from_numpy(self.x[i].astype(np.int64, copy=False))
        if self.y is None:
            return tokens
        return tokens, torch.tensor(int(self.y[i]), dtype=torch.long)


class BiLSTMAttentionPool(nn.Module):
    """BiLSTM encoder with padding-aware mean/max pooling."""

    def __init__(
        self, vocab_size, embedding_dim=128, hidden_dim=128, dropout=0.3, pad_idx=0
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 4, 2)

    def forward(self, input_ids):
        mask = input_ids.ne(0)
        outputs, _ = self.lstm(self.dropout(self.embedding(input_ids)))
        mf = mask.unsqueeze(-1).to(outputs.dtype)
        mean = (outputs * mf).sum(1) / mf.sum(1).clamp(min=1.0)
        maximum = (
            outputs.masked_fill(~mask.unsqueeze(-1), torch.finfo(outputs.dtype).min)
            .max(1)
            .values
        )
        maximum = torch.where(
            torch.isfinite(maximum), maximum, torch.zeros_like(maximum)
        )
        return self.classifier(self.dropout(torch.cat([mean, maximum], dim=1)))
