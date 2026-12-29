"""PyTorch BiLSTM document classifier and vocabulary utilities."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def build_vocabulary(texts: Iterable[str], max_vocab_size: int) -> dict[str, int]:
    """Build a word-to-index vocabulary strictly from training documents."""
    counter: Counter[str] = Counter()
    for doc in texts:
        counter.update(str(doc).split())

    vocab: dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    limit = max(0, max_vocab_size - 2)
    for word, _ in counter.most_common(limit):
        vocab[word] = len(vocab)
    return vocab


def encode_texts(texts: Iterable[str], vocab: dict[str, int], max_len: int) -> np.ndarray:
    """Convert documents into fixed-length padded integer token sequences."""
    unk_idx = vocab[UNK_TOKEN]
    pad_idx = vocab[PAD_TOKEN]
    rows: list[list[int]] = []
    for doc in texts:
        tokens = [vocab.get(w, unk_idx) for w in str(doc).split()[:max_len]]
        if len(tokens) < max_len:
            tokens.extend([pad_idx] * (max_len - len(tokens)))
        rows.append(tokens)
    return np.asarray(rows, dtype=np.int64)


class BiLSTMClassifier(nn.Module):
    """Configurable 1-layer (or multi-layer) BiLSTM text classifier with masked pooling."""

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 1,
        bidirectional: bool = True,
        dropout: float = 0.5,
        fc_dim: int = 64,
        inner_dropout_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        # Embedding and pre-output dropout are a fraction of the main dropout rate
        self.emb_dropout = nn.Dropout(dropout * inner_dropout_ratio)
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=True,
            dropout=lstm_dropout,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        # Mean + max pooling over sequence outputs produces 2 * out_dim features
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, fc_dim),
            nn.ReLU(),
            nn.Dropout(dropout * inner_dropout_ratio),
            nn.Linear(fc_dim, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute logits for a batch of padded token IDs."""
        mask = (input_ids != 0).unsqueeze(-1)  # (B, L, 1)
        emb = self.emb_dropout(self.embedding(input_ids))
        seq_out, _ = self.lstm(emb)  # (B, L, H)

        mask_float = mask.float()
        lengths = mask_float.sum(dim=1).clamp(min=1.0)
        mean_pool = (seq_out * mask_float).sum(dim=1) / lengths

        masked_for_max = seq_out.masked_fill(~mask, -1e9)
        max_pool = masked_for_max.max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=1)
        return self.classifier(pooled)
