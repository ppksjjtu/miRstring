#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from modeling_rinal_min import ids_to_seq_strings


NUC_VOCAB: Dict[str, int] = {"A": 1, "C": 2, "G": 3, "U": 4, "N": 5}
STRUCT_VOCAB: Dict[str, int] = {".": 1, "(": 2, ")": 3}


def norm_seq(seq: str) -> str:
    seq = (seq or "").strip().upper().replace("T", "U")
    out = []
    for ch in seq:
        out.append(ch if ch in ("A", "C", "G", "U") else "N")
    return "".join(out)


def encode_seq(seq: str) -> List[int]:
    return [NUC_VOCAB.get(ch, 5) for ch in norm_seq(seq)]


def encode_struct(struct: str, length: int) -> List[int]:
    st = "".join(ch for ch in (struct or "") if ch in ".()")
    if len(st) != length:
        st = "." * length
    return [STRUCT_VOCAB.get(ch, 1) for ch in st]


def read_fasta(path: str) -> List[Tuple[str, str]]:
    recs: List[Tuple[str, str]] = []
    rid: Optional[str] = None
    seq_chunks: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if rid is not None:
                    recs.append((rid, "".join(seq_chunks)))
                rid = line[1:].split()[0]
                seq_chunks = []
            else:
                seq_chunks.append(line)
        if rid is not None:
            recs.append((rid, "".join(seq_chunks)))
    return recs

from pathlib import Path
from typing import Iterable, Tuple, Union, Optional

def write_fasta(
    recs: Iterable[Tuple[str, str]],
    path: Union[str, Path],
    wrap: int = 80,
    mkdir: bool = True,
) -> None:
    """
    Write FASTA records to file.

    Args:
        recs: iterable of (seq_id, seq_string)
        path: output fasta path
        wrap: line wrap length (default 80); set <=0 to write in one line
        mkdir: whether to create parent dir
    """
    path = Path(path)
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)

    def _clean_seq(s: str) -> str:
        if s is None:
            return ""
        # remove whitespace/newlines
        return "".join(str(s).split())

    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rid, seq in recs:
            rid = str(rid).strip().split()[0] if rid is not None else "unknown"
            seq = _clean_seq(seq)

            f.write(f">{rid}\n")
            if wrap and wrap > 0:
                for i in range(0, len(seq), wrap):
                    f.write(seq[i:i + wrap] + "\n")
            else:
                f.write(seq + "\n")



@dataclass
class SampleItem:
    sample_id: str
    hp_ids: List[int]
    st_ids: List[int]
    label: int


def _truncate_ids(ids: Sequence[int], max_len: int) -> List[int]:
    if len(ids) <= max_len:
        return list(ids)
    return list(ids[:max_len])


def load_positive_json(path: str, max_len: int) -> List[SampleItem]:
    with open(path, "r", encoding="utf-8") as f:
        data: Dict[str, Dict[str, Any]] = json.load(f)

    items: List[SampleItem] = []
    for gid, rec in data.items():
        hp_ids = rec.get("hp_ids")
        st_ids = rec.get("st_ids")
        if hp_ids is not None and st_ids is not None:
            hp = _truncate_ids(hp_ids, max_len)
            st = _truncate_ids(st_ids, max_len)
            if len(st) != len(hp):
                st = encode_struct(rec.get("pri_structure", ""), len(hp))
        else:
            seq = norm_seq(rec.get("pri_seq", ""))
            st = rec.get("pri_structure", "")
            if len(seq) > max_len:
                seq = seq[:max_len]
                st = st[:max_len]
            hp = encode_seq(seq)
            st = encode_struct(st, len(hp))
        if not hp:
            continue
        items.append(SampleItem(sample_id=str(gid), hp_ids=hp, st_ids=st, label=1))
    return items


def load_negative_fasta(path: str, max_len: int) -> List[SampleItem]:
    recs = read_fasta(path)
    items: List[SampleItem] = []
    for rid, raw in recs:
        seq = norm_seq(raw)
        if not seq:
            continue
        if len(seq) > max_len:
            seq = seq[:max_len]
        hp = encode_seq(seq)
        st = encode_struct("." * len(seq), len(seq))
        items.append(SampleItem(sample_id=str(rid), hp_ids=hp, st_ids=st, label=0))
    return items

def load_negative_json(path: str, max_len: int) -> List[SampleItem]:
    with open(path, "r", encoding="utf-8") as f:
        data: Dict[str, Dict[str, Any]] = json.load(f)

    items: List[SampleItem] = []
    for gid, rec in data.items():
        hp_ids = rec.get("hp_ids")
        st_ids = rec.get("st_ids")
        if hp_ids is not None and st_ids is not None:
            hp = _truncate_ids(hp_ids, max_len)
            st = _truncate_ids(st_ids, max_len)
            if len(st) != len(hp):
                st = encode_struct(rec.get("pri_structure", ""), len(hp))
        else:
            seq = norm_seq(rec.get("pri_seq", ""))
            st_raw = rec.get("pri_structure", "")
            if len(seq) > max_len:
                seq = seq[:max_len]
                st_raw = st_raw[:max_len]
            hp = encode_seq(seq)
            st = encode_struct(st_raw, len(hp))
        if not hp:
            continue
        items.append(SampleItem(sample_id=str(gid), hp_ids=hp, st_ids=st, label=0))
    return items



def load_audit_ids(path: Optional[str]) -> Optional[set]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return set(str(x) for x in data)
    if isinstance(data, dict):
        for key in ("val_ids", "val", "valid", "val_samples", "audit_samples", "ids"):
            if key in data and isinstance(data[key], list):
                return set(str(x) for x in data[key])
    return None


def split_train_val(
    items: Sequence[SampleItem],
    val_ids: Optional[set],
    seed: int,
    val_ratio: float,
) -> Tuple[List[SampleItem], List[SampleItem]]:
    if val_ids:
        train_items = [x for x in items if x.sample_id not in val_ids]
        val_items = [x for x in items if x.sample_id in val_ids]
        return train_items, val_items

    rng = np.random.RandomState(seed)
    indices = np.arange(len(items))
    rng.shuffle(indices)
    split = int(len(indices) * (1.0 - val_ratio))
    train_idx = indices[:split]
    val_idx = indices[split:]
    train_items = [items[i] for i in train_idx]
    val_items = [items[i] for i in val_idx]
    return train_items, val_items


def pad_batch(batch: Sequence[SampleItem], device: torch.device):
    max_len = max(len(x.hp_ids) for x in batch)
    hp = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
    st = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
    attn = torch.zeros((len(batch), max_len), dtype=torch.bool, device=device)
    labels = torch.zeros((len(batch),), dtype=torch.float32, device=device)
    sample_ids: List[str] = []
    for i, item in enumerate(batch):
        L = len(item.hp_ids)
        hp[i, :L] = torch.tensor(item.hp_ids, dtype=torch.long, device=device)
        st[i, :L] = torch.tensor(item.st_ids, dtype=torch.long, device=device)
        attn[i, :L] = True
        labels[i] = float(item.label)
        sample_ids.append(item.sample_id)
    return hp, st, attn, labels, sample_ids


def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).float()
    denom = m.sum(dim=1).clamp(min=1.0)
    return (h * m).sum(dim=1) / denom


def extract_shared_repr(
    model: nn.Module,
    hp_ids: torch.Tensor,
    st_ids: torch.Tensor,
    attn_mask: torch.Tensor,
) -> torch.Tensor:
    seqs = ids_to_seq_strings(hp_ids, attn_mask)
    T = hp_ids.shape[1]
    r_feat = model.backbone(seqs, T=T)
    s_feat = model.struct_emb(st_ids)
    z = model.fuser(r_feat, s_feat)
    if not isinstance(model.pos, nn.Identity):
        z = model.pos(z)
    if isinstance(model.shared, nn.Identity):
        return z
    key_padding_mask = ~attn_mask
    return model.shared(z, src_key_padding_mask=key_padding_mask)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(int)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score)
    y_true_sorted = y_true[order]
    cum_pos = np.cumsum(y_true_sorted)
    precision = cum_pos / (np.arange(len(y_true_sorted)) + 1)
    return float(precision[y_true_sorted == 1].sum() / n_pos)


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(int)
    n_pos = int(y_true.sum())
    n_neg = int((1 - y_true).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score)
    sorted_scores = y_score[order]
    ranks = np.empty_like(sorted_scores, dtype=float)
    n = len(sorted_scores)
    i = 0
    rank = 1
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = (rank + (rank + (j - i) - 1)) / 2.0
        ranks[i:j] = avg_rank
        rank += (j - i)
        i = j
    ranks_full = np.empty_like(ranks)
    ranks_full[order] = ranks
    sum_ranks_pos = ranks_full[y_true == 1].sum()
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_metrics(y_true: np.ndarray, logits: np.ndarray) -> Dict[str, Any]:
    probs = sigmoid_np(logits)
    preds = (probs >= 0.5).astype(int)
    y_true = y_true.astype(int)

    tp = int(((preds == 1) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())

    total = tp + tn + fp + fn
    acc = (tp + tn) / total if total else 0.0
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    bal_acc = 0.5 * (tpr + tnr)

    f1_pos = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    f1_neg = (2 * tn) / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
    f1_macro = 0.5 * (f1_pos + f1_neg)

    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom else 0.0

    roc_auc = roc_auc_score(y_true, probs)
    pr_auc = average_precision(y_true, probs)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "f1_macro": f1_macro,
        "mcc": mcc,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


class ClassifierHead(nn.Module):
    def __init__(self, d_in: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


__all__ = [
    "SampleItem",
    "ClassifierHead",
    "encode_seq",
    "encode_struct",
    "extract_shared_repr",
    "load_audit_ids",
    "load_negative_fasta",
    "load_positive_json",
    "masked_mean",
    "norm_seq",
    "pad_batch",
    "read_fasta",
    "write_fasta",
    "split_train_val",
    "compute_metrics",
]
