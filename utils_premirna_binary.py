import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("premirna_binary")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_seq(seq: str) -> str:
    seq = seq.strip().upper().replace("T", "U")
    return "".join(ch if ch in {"A", "U", "C", "G", "N"} else "N" for ch in seq)


def read_fasta(path: Path) -> List[Tuple[str, str]]:
    records = []
    name = None
    seq_chunks: List[str] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(seq_chunks)))
                name = line[1:].strip()
                seq_chunks = []
            else:
                seq_chunks.append(line)
        if name is not None:
            records.append((name, "".join(seq_chunks)))
    return records


def load_pos_samples(path: Path) -> List[Dict]:
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        if "data" in data and isinstance(data["data"], list):
            return data["data"]
        if "samples" in data and isinstance(data["samples"], list):
            return data["samples"]
        return list(data.values())
    return data


def _sample_identifier(sample: Dict) -> Optional[str]:
    for key in ("super_id", "id", "name", "uid"):
        if key in sample:
            return str(sample[key])
    return None


def load_audit_val_ids(path: Path) -> Optional[set]:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return {str(item) for item in data}
    if isinstance(data, dict):
        for key in ("val", "val_ids", "valid_ids", "audit_ids", "ids"):
            if key in data and isinstance(data[key], list):
                return {str(item) for item in data[key]}
        if "val_indices" in data and isinstance(data["val_indices"], list):
            return {str(item) for item in data["val_indices"]}
    return None


def split_train_val(
    pos_samples: List[Dict],
    neg_samples: List[Dict],
    audit_ids: Optional[set],
    seed: int,
    val_ratio: float,
) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    pos_train: List[Dict] = []
    pos_val: List[Dict] = []
    if audit_ids:
        for sample in pos_samples:
            sid = _sample_identifier(sample)
            seq = sample.get("pri_seq")
            if (sid and sid in audit_ids) or (seq and seq in audit_ids):
                pos_val.append(sample)
            else:
                pos_train.append(sample)
    else:
        indices = list(range(len(pos_samples)))
        rng.shuffle(indices)
        split = int(len(indices) * (1 - val_ratio))
        train_idx = set(indices[:split])
        for idx, sample in enumerate(pos_samples):
            if idx in train_idx:
                pos_train.append(sample)
            else:
                pos_val.append(sample)

    neg_indices = list(range(len(neg_samples)))
    rng.shuffle(neg_indices)
    split = int(len(neg_indices) * (1 - val_ratio))
    train_idx = set(neg_indices[:split])
    neg_train: List[Dict] = []
    neg_val: List[Dict] = []
    for idx, sample in enumerate(neg_samples):
        if idx in train_idx:
            neg_train.append(sample)
        else:
            neg_val.append(sample)

    return pos_train + neg_train, pos_val + neg_val


def build_vocab_from_cfg(cfg: Dict, key: str, default: Dict[str, int]) -> Dict[str, int]:
    if not cfg:
        return default
    data_cfg = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    vocab = data_cfg.get(key)
    if isinstance(vocab, dict):
        return vocab
    return default


def encode_sequence(seq: str, vocab: Dict[str, int], pad_to: Optional[int] = None) -> List[int]:
    ids = [vocab.get(ch, vocab.get("N", 0)) for ch in seq]
    if pad_to is not None and len(ids) < pad_to:
        pad_id = vocab.get("<pad>", vocab.get("PAD", 0))
        ids += [pad_id] * (pad_to - len(ids))
    return ids


def ids_to_seq_strings(ids: torch.Tensor, vocab: Dict[str, int]) -> List[str]:
    inv_vocab = {idx: token for token, idx in vocab.items()}
    seqs = []
    for row in ids.tolist():
        tokens = [inv_vocab.get(idx, "N") for idx in row]
        seqs.append("".join(tokens))
    return seqs


@dataclass
class Sample:
    hp_ids: torch.Tensor
    st_ids: torch.Tensor
    attn_mask: torch.Tensor
    label: torch.Tensor


class PremirnaBinaryDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        samples: List[Dict],
        hp_vocab: Dict[str, int],
        st_vocab: Dict[str, int],
        max_len: int,
    ) -> None:
        self.samples = samples
        self.hp_vocab = hp_vocab
        self.st_vocab = st_vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        sample = self.samples[idx]
        seq = normalize_seq(sample["pri_seq"])
        struct = sample.get("pri_structure", "." * len(seq))
        struct = struct.strip()
        if len(struct) != len(seq):
            struct = "." * len(seq)

        seq = seq[: self.max_len]
        struct = struct[: self.max_len]
        length = len(seq)

        hp_ids = torch.tensor(encode_sequence(seq, self.hp_vocab, pad_to=self.max_len))
        st_ids = torch.tensor(encode_sequence(struct, self.st_vocab, pad_to=self.max_len))
        attn_mask = torch.zeros(self.max_len, dtype=torch.bool)
        attn_mask[:length] = True
        label = torch.tensor(float(sample["label"]))
        return Sample(hp_ids=hp_ids, st_ids=st_ids, attn_mask=attn_mask, label=label)


def collate_fn(batch: Sequence[Sample]) -> Dict[str, torch.Tensor]:
    hp_ids = torch.stack([item.hp_ids for item in batch])
    st_ids = torch.stack([item.st_ids for item in batch])
    attn_mask = torch.stack([item.attn_mask for item in batch])
    labels = torch.stack([item.label for item in batch])
    return {
        "hp_ids": hp_ids,
        "st_ids": st_ids,
        "attn_mask": attn_mask,
        "labels": labels,
    }


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    y_pred = (y_prob >= 0.5).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    acc = (tp + tn) / max(len(y_true), 1)
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    bal_acc = 0.5 * (tpr + tnr)
    precision = tp / max(tp + fp, 1)
    recall = tpr
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    mcc_num = (tp * tn) - (fp * fn)
    mcc_den = np.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
    mcc = mcc_num / mcc_den if mcc_den else 0.0

    metrics.update(
        {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "f1": f1,
            "mcc": float(mcc),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        }
    )

    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        metrics["pr_auc"] = average_precision_score(y_true, y_prob)
    except Exception:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    return metrics
