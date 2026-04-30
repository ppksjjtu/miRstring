#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from modeling_rinal_min import CFG_MODEL, make_model_from_cfg
from utils_premirna_binary import compute_metrics, encode_seq, encode_struct, norm_seq


CLASS_TO_SUPER_ID = {
    "metazoa": 0,
    "viridiplantae": 1,
    "viruses": 2,
    "otherprotists": 3,
    "other": 3,
}


@dataclass
class GuideArmItem:
    sample_id: str
    hp_ids: List[int]
    st_ids: List[int]
    super_id: int
    label: int  # 1: guide=5p, 0: guide=3p
    guide_arm_true: str
    star_arm_true: str
    guide_name: str
    star_name: str


class GuideArmDataset(Dataset):
    def __init__(self, items: Sequence[GuideArmItem]):
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> GuideArmItem:
        return self.items[idx]


class GuideArmHead(nn.Module):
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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Train a frozen-backbone guide-arm classification head (guide_is_5p)."
    )
    ap.add_argument("--backbone-ckpt", type=str, required=True)
    ap.add_argument("--outdir", type=str, required=True)

    # split mode A: explicit
    ap.add_argument("--train-json", type=str, default=None)
    ap.add_argument("--val-json", type=str, default=None)

    # split mode B: random split from one positive json
    ap.add_argument("--pos-json", type=str, default=None)
    ap.add_argument("--val-ratio", type=float, default=0.1)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=250)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", action="store_true")

    ap.add_argument("--pool-mode", type=str, choices=["span_only", "mixed"], default="mixed")
    ap.add_argument("--head-hidden", type=int, default=256)
    ap.add_argument("--head-dropout", type=float, default=0.2)

    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--save-best-by", choices=["auroc", "auprc", "loss"], default="auroc")

    ap.add_argument("--default-super-id", type=int, default=0)
    ap.add_argument("--save-val-pred", action="store_true", help="write val_pred.tsv for best epoch")
    ap.add_argument("--early-stop", action="store_true",
                help="enable early stopping, monitored by --save-best-by")
    ap.add_argument("--patience", type=int, default=5,
                help="stop if no improvement for this many epochs")
    ap.add_argument("--min-delta", type=float, default=0.0,
                help="minimum improvement to reset patience")

    ap.add_argument("--explain", action="store_true",
                help="after training, export weight maps and gradient importance curves on val set")
    ap.add_argument("--explain-max-n", type=int, default=0,
                help="max samples to export (0 means all val)")
    ap.add_argument("--align-k", type=int, default=5,
                help="flank length (nt) for alignment around start/end")
    ap.add_argument("--align-nbin", type=int, default=60,
                help="number of bins to resample inside span [s,e]")

    return ap.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_logger(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / "train.log"

    def log(msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    return log


def infer_super_id(record: Dict[str, Any], default_super_id: int) -> int:
    if "super_id" in record:
        try:
            return int(record["super_id"])
        except Exception:
            pass
    raw_cls = str(record.get("class", "")).strip().lower()
    if raw_cls in CLASS_TO_SUPER_ID:
        return CLASS_TO_SUPER_ID[raw_cls]
    return int(default_super_id)


def find_first_span(haystack: str, needle: str) -> Optional[Tuple[int, int]]:
    idx = haystack.find(needle)
    if idx < 0:
        return None
    return idx, idx + len(needle)


def arm_from_span(span: Tuple[int, int], total_len: int) -> str:
    s, e = span
    mid = total_len / 2.0
    overlap_first = max(0.0, min(float(e), mid) - float(s))
    overlap_second = max(0.0, float(e) - max(float(s), mid))
    return "5p" if overlap_first >= overlap_second else "3p"


def prepare_items_from_json(
    json_path: str,
    max_len: int,
    default_super_id: int,
) -> Tuple[List[GuideArmItem], Dict[str, int]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data: Dict[str, Dict[str, Any]] = json.load(f)

    stats = {
        "total_records": 0,
        "kept": 0,
        "skip_no_mature": 0,
        "skip_not_2": 0,
        "skip_star_count": 0,
        "skip_match_fail": 0,
        "skip_same_arm": 0,
    }

    items: List[GuideArmItem] = []

    for rid, rec in data.items():
        stats["total_records"] += 1

        mature = rec.get("mature_seqs")
        if not isinstance(mature, dict) or len(mature) == 0:
            stats["skip_no_mature"] += 1
            continue

        if len(mature) != 2:
            stats["skip_not_2"] += 1
            continue

        star_names = [k for k in mature.keys() if str(k).endswith("*")]
        guide_names = [k for k in mature.keys() if not str(k).endswith("*")]
        if len(star_names) != 1 or len(guide_names) != 1:
            stats["skip_star_count"] += 1
            continue

        guide_name, star_name = str(guide_names[0]), str(star_names[0])
        guide_seq = norm_seq(str(mature[guide_name]))
        star_seq = norm_seq(str(mature[star_name]))

        pri_seq = norm_seq(str(rec.get("pri_seq", "")))
        if not pri_seq:
            stats["skip_match_fail"] += 1
            continue

        # keep the model input consistent with max_len
        pri_seq = pri_seq[:max_len]
        guide_span = find_first_span(pri_seq, guide_seq)
        star_span = find_first_span(pri_seq, star_seq)
        if guide_span is None or star_span is None:
            stats["skip_match_fail"] += 1
            continue

        guide_arm = arm_from_span(guide_span, total_len=len(pri_seq))
        star_arm = arm_from_span(star_span, total_len=len(pri_seq))
        if guide_arm == star_arm:
            stats["skip_same_arm"] += 1
            continue

        label = 1 if guide_arm == "5p" else 0
        struct = str(rec.get("pri_structure", ""))[: len(pri_seq)]
        hp_ids = encode_seq(pri_seq)
        st_ids = encode_struct(struct, len(hp_ids))
        if not hp_ids:
            stats["skip_match_fail"] += 1
            continue

        item = GuideArmItem(
            sample_id=str(rid),
            hp_ids=hp_ids,
            st_ids=st_ids,
            super_id=infer_super_id(rec, default_super_id=default_super_id),
            label=label,
            guide_arm_true=guide_arm,
            star_arm_true=star_arm,
            guide_name=guide_name,
            star_name=star_name,
        )
        items.append(item)
        stats["kept"] += 1

    return items, stats


def split_train_val(
    items: Sequence[GuideArmItem],
    val_ratio: float,
    seed: int,
) -> Tuple[List[GuideArmItem], List[GuideArmItem]]:
    rng = np.random.RandomState(seed)
    idx = np.arange(len(items))
    rng.shuffle(idx)
    split = int(len(idx) * (1.0 - val_ratio))
    train_idx = idx[:split]
    val_idx = idx[split:]
    return [items[i] for i in train_idx], [items[i] for i in val_idx]


def collate_guide_arm(batch: Sequence[GuideArmItem]) -> Dict[str, Any]:
    max_len = max(len(x.hp_ids) for x in batch)
    B = len(batch)
    hp = torch.zeros((B, max_len), dtype=torch.long)
    st = torch.zeros((B, max_len), dtype=torch.long)
    attn = torch.zeros((B, max_len), dtype=torch.bool)
    super_id = torch.zeros((B,), dtype=torch.long)
    labels = torch.zeros((B,), dtype=torch.float32)

    sample_ids: List[str] = []
    guide_arms: List[str] = []
    star_arms: List[str] = []
    guide_names: List[str] = []
    star_names: List[str] = []

    for i, item in enumerate(batch):
        L = len(item.hp_ids)
        hp[i, :L] = torch.tensor(item.hp_ids, dtype=torch.long)
        st[i, :L] = torch.tensor(item.st_ids, dtype=torch.long)
        attn[i, :L] = True
        super_id[i] = int(item.super_id)
        labels[i] = float(item.label)

        sample_ids.append(item.sample_id)
        guide_arms.append(item.guide_arm_true)
        star_arms.append(item.star_arm_true)
        guide_names.append(item.guide_name)
        star_names.append(item.star_name)

    return {
        "hp_ids": hp,
        "st_ids": st,
        "attn_mask": attn,
        "super_id": super_id,
        "labels": labels,
        "sample_ids": sample_ids,
        "guide_arm_true": guide_arms,
        "star_arm_true": star_arms,
        "guide_name": guide_names,
        "star_name": star_names,
    }


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    masked_logits = logits.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(masked_logits, dim=dim)
    probs = probs * mask.to(probs.dtype)
    denom = probs.sum(dim=dim, keepdim=True).clamp(min=1e-12)
    return probs / denom


def pooled_span_repr(
    h_tail: torch.Tensor,
    p_start: torch.Tensor,
    p_end: torch.Tensor,
    attn_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    return:
      h_span, h_start, h_end,
      w_span (soft membership),
      p_start_norm, p_end_norm
    """
    p_start = p_start * attn_mask.to(p_start.dtype)
    p_end = p_end * attn_mask.to(p_end.dtype)

    cdf_start = torch.cumsum(p_start, dim=-1)
    sf_end = torch.flip(torch.cumsum(torch.flip(p_end, dims=[-1]), dim=-1), dims=[-1])

    w_span = cdf_start * sf_end
    w_span = w_span * attn_mask.to(w_span.dtype)
    w_span = w_span / w_span.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    p_start = p_start / p_start.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    p_end = p_end / p_end.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    h_span = torch.einsum("bl,bld->bd", w_span, h_tail)
    h_start = torch.einsum("bl,bld->bd", p_start, h_tail)
    h_end = torch.einsum("bl,bld->bd", p_end, h_tail)
    return h_span, h_start, h_end, w_span, p_start, p_end


def build_pair_features(
    h_tail: torch.Tensor,
    out_logits: Dict[str, torch.Tensor],
    attn_mask: torch.Tensor,
    pool_mode: str,
) -> torch.Tensor:
    p_s5 = masked_softmax(out_logits["start5"], attn_mask)
    p_e5 = masked_softmax(out_logits["end5"], attn_mask)
    p_s3 = masked_softmax(out_logits["start3"], attn_mask)
    p_e3 = masked_softmax(out_logits["end3"], attn_mask)

    # pooled_span_repr 现在返回: (h_span, h_start, h_end, w_span, p_start_norm, p_end_norm)
    h5_span, h5_start, h5_end, _, _, _ = pooled_span_repr(h_tail, p_s5, p_e5, attn_mask)
    h3_span, h3_start, h3_end, _, _, _ = pooled_span_repr(h_tail, p_s3, p_e3, attn_mask)

    if pool_mode == "span_only":
        arm5 = h5_span
        arm3 = h3_span
    elif pool_mode == "mixed":
        arm5 = torch.cat([h5_span, h5_start, h5_end], dim=-1)
        arm3 = torch.cat([h3_span, h3_start, h3_end], dim=-1)
    else:
        raise ValueError(f"Unsupported pool_mode: {pool_mode}")

    pair_x = torch.cat([arm5, arm3, arm5 - arm3, arm5 * arm3], dim=-1)
    return pair_x
def align_curve_by_se(
    curve_1d: np.ndarray,
    s: int,
    e: int,
    k: int = 5,
    nbin: int = 60,
) -> np.ndarray:
    """
    Align a length-L curve to fixed length (k + nbin + k) using predicted boundaries.
    - left flank: [s-k, s)
    - middle: resample curve[s:e+1] to nbin bins (linear interp)
    - right flank: (e, e+k]
    """
    L = int(curve_1d.shape[0])
    s = int(max(0, min(L - 1, s)))
    e = int(max(0, min(L - 1, e)))
    if s > e:
        s, e = e, s

    out = np.zeros((k + nbin + k,), dtype=np.float32)

    # left flank
    for j in range(k):
        idx = s - k + j
        if 0 <= idx < L:
            out[j] = float(curve_1d[idx])

    # middle (resample)
    mid = curve_1d[s:e + 1]
    if mid.size == 1:
        out[k:k + nbin] = float(mid[0])
    else:
        x_old = np.linspace(0.0, 1.0, num=mid.size, dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, num=nbin, dtype=np.float32)
        out[k:k + nbin] = np.interp(x_new, x_old, mid).astype(np.float32)

    # right flank
    for j in range(k):
        idx = e + 1 + j
        if 0 <= idx < L:
            out[k + nbin + j] = float(curve_1d[idx])

    return out

def _resolve_tail_modules(model: nn.Module) -> Tuple[List[nn.Module], List[int]]:
    if hasattr(model, "tails") and isinstance(model.tails, nn.ModuleList):
        return list(model.tails), list(range(len(model.tails)))

    discovered: List[Tuple[int, nn.Module]] = []
    for name, mod in model.named_modules():
        lname = name.lower()
        if "tail" in lname and isinstance(mod, nn.Module) and mod is not model:
            # extract trailing integer if present
            cid = -1
            parts = name.replace("[", ".").replace("]", "").split(".")
            for p in reversed(parts):
                if p.isdigit():
                    cid = int(p)
                    break
            discovered.append((cid, mod))

    if discovered:
        # keep deterministic order by cid then name order (already traversal order)
        modules = [x[1] for x in discovered]
        cids = [x[0] for x in discovered]
        return modules, cids

    attrs = ", ".join(sorted(dir(model))[:120])
    raise RuntimeError(
        "Cannot find tail encoder modules. "
        "Please align module names manually. Available model attributes (partial): "
        f"{attrs}"
    )


def extract_tail_repr(
    model: nn.Module,
    hp_ids: torch.Tensor,
    st_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    super_id: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    tail_modules, tail_cids = _resolve_tail_modules(model)
    captured: Dict[int, torch.Tensor] = {}
    hooks = []

    for tail_mod, cid in zip(tail_modules, tail_cids):
        def _make_hook(c: int):
            def _hook(_m, _inp, output):
                out = output[0] if isinstance(output, (tuple, list)) else output
                if isinstance(out, torch.Tensor):
                    captured[c] = out.detach()
            return _hook

        hooks.append(tail_mod.register_forward_hook(_make_hook(cid)))

    try:
        out = model(hp_ids, st_ids, attn_mask, super_id=super_id)
    finally:
        for h in hooks:
            h.remove()

    if not captured:
        raise RuntimeError(
            "Tail hook captured nothing. Confirm tail module names and forward path for this checkpoint."
        )

    B, T = hp_ids.shape
    # infer D from first captured tensor
    first = next(iter(captured.values()))
    D = int(first.shape[-1])
    h_tail = first.new_zeros((B, T, D))

    for cid in super_id.unique().tolist():
        cid_int = int(cid)
        mask = (super_id == cid_int)
        if not mask.any():
            continue
        if cid_int not in captured:
            if -1 in captured and captured[-1].shape[0] == int(mask.sum().item()):
                h_tail[mask] = captured[-1]
                continue
            raise RuntimeError(
                f"No captured tail output for super_id={cid_int}; captured keys={sorted(captured.keys())}"
            )
        h_tail[mask] = captured[cid_int]

    out_detached = {k: v.detach() for k, v in out.items() if isinstance(v, torch.Tensor)}
    return h_tail.detach(), out_detached


def save_head_checkpoint(
    path: Path,
    head: nn.Module,
    cfg: Dict[str, Any],
    backbone_ckpt: str,
    epoch: int,
    metrics: Dict[str, Any],
) -> None:
    payload = {
        "head": head.state_dict(),
        "cfg": cfg,
        "backbone_ckpt": backbone_ckpt,
        "epoch": epoch,
        "metrics": metrics,
    }
    torch.save(payload, path)


def evaluate(
    model: nn.Module,
    head: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pool_mode: str,
    amp: bool,
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    head.eval()
    loss_fn = nn.BCEWithLogitsLoss()
    losses: List[float] = []

    all_y: List[np.ndarray] = []
    all_logits: List[np.ndarray] = []
    val_rows: List[Dict[str, Any]] = []

    for batch in loader:
        hp_ids = batch["hp_ids"].to(device, non_blocking=True)
        st_ids = batch["st_ids"].to(device, non_blocking=True)
        attn = batch["attn_mask"].to(device, non_blocking=True)
        sid = batch["super_id"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)

        with torch.no_grad():
            h_tail, out_logits = extract_tail_repr(model, hp_ids, st_ids, attn, sid)
            x = build_pair_features(h_tail, out_logits, attn, pool_mode=pool_mode).detach()

        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = head(x)
            loss = loss_fn(logits, y)

        losses.append(float(loss.detach().cpu().item()))
        all_y.append(y.detach().cpu().numpy())
        all_logits.append(logits.detach().cpu().numpy())

        probs = torch.sigmoid(logits).detach().cpu().numpy()
        logits_np = logits.detach().cpu().numpy()
        y_np = y.detach().cpu().numpy()

        for i, sid_ in enumerate(batch["sample_ids"]):
            val_rows.append(
                {
                    "id": sid_,
                    "y_true": int(y_np[i]),
                    "prob": float(probs[i]),
                    "logit": float(logits_np[i]),
                    "guide_arm_true": batch["guide_arm_true"][i],
                    "star_arm_true": batch["star_arm_true"][i],
                }
            )

    y_true = np.concatenate(all_y, axis=0) if all_y else np.array([], dtype=np.float32)
    logits_all = np.concatenate(all_logits, axis=0) if all_logits else np.array([], dtype=np.float32)

    metric = compute_metrics(y_true, logits_all)
    val_loss = float(np.mean(losses)) if losses else float("nan")
    report = {
        "loss": val_loss,
        "AUROC": metric["roc_auc"],
        "AUPRC": metric["pr_auc"],
        "ACC": metric["accuracy"],
        "BalACC": metric["balanced_accuracy"],
        "MCC": metric["mcc"],
    }
    return val_loss, report, val_rows

@torch.no_grad()
def _get_probs_and_wspan(
    h_tail: torch.Tensor,
    out_logits: Dict[str, torch.Tensor],
    attn_mask: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    # probs
    p_s5 = masked_softmax(out_logits["start5"], attn_mask)
    p_e5 = masked_softmax(out_logits["end5"], attn_mask)
    p_s3 = masked_softmax(out_logits["start3"], attn_mask)
    p_e3 = masked_softmax(out_logits["end3"], attn_mask)

    # w_span (and normalized p start/end)
    _, _, _, w5, ps5, pe5 = pooled_span_repr(h_tail, p_s5, p_e5, attn_mask)
    _, _, _, w3, ps3, pe3 = pooled_span_repr(h_tail, p_s3, p_e3, attn_mask)

    return {
        "p_s5": ps5, "p_e5": pe5, "w5": w5,
        "p_s3": ps3, "p_e3": pe3, "w3": w3,
    }

def export_explanations_span_only(
    model: nn.Module,
    head: nn.Module,
    loader: DataLoader,
    device: torch.device,
    outdir: Path,
    k: int = 5,
    nbin: int = 60,
    max_n: int = 0,
    amp: bool = False,
) -> None:
    """
    Export:
      - aligned weights (w5,w3) and boundary probs (p_s*, p_e*)
      - aligned gradient importance curve ||d logit / d H_tail|| per position
    Uses batch_size=1 (recommended) so gradients are per-sample.
    """
    outdir.mkdir(parents=True, exist_ok=True)

    rows_meta = []
    aligned_w5 = []
    aligned_w3 = []
    aligned_ps5 = []
    aligned_pe5 = []
    aligned_ps3 = []
    aligned_pe3 = []
    aligned_imp5 = []
    aligned_imp3 = []

    head.eval()
    model.eval()

    n_done = 0
    for batch in loader:
        if max_n and n_done >= max_n:
            break

        # enforce batch_size==1 for clean per-sample gradients
        hp_ids = batch["hp_ids"].to(device)
        st_ids = batch["st_ids"].to(device)
        attn = batch["attn_mask"].to(device)
        sid = batch["super_id"].to(device)
        y = batch["labels"].to(device)

        # 1) backbone forward (no grad), capture H_tail + logits
        with torch.no_grad():
            h_tail, out_logits = extract_tail_repr(model, hp_ids, st_ids, attn, sid)

        # 2) get probs + w_span (no grad)
        pw = _get_probs_and_wspan(h_tail, out_logits, attn)

        # predicted boundary indices (argmax of probs)
        ps5 = pw["p_s5"][0].detach().cpu().numpy()
        pe5 = pw["p_e5"][0].detach().cpu().numpy()
        ps3 = pw["p_s3"][0].detach().cpu().numpy()
        pe3 = pw["p_e3"][0].detach().cpu().numpy()
        s5_hat = int(ps5.argmax())
        e5_hat = int(pe5.argmax())
        s3_hat = int(ps3.argmax())
        e3_hat = int(pe3.argmax())

        # 3) gradient importance wrt H_tail (span-only)
        H = h_tail.detach().requires_grad_(True)  # leaf
        # build pair features in span_only mode using H (grad flows into H)
        x = build_pair_features(H, out_logits, attn, pool_mode="span_only")

        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logit = head(x)  # shape [1]
        # compute grad of logit wrt H
        head.zero_grad(set_to_none=True)
        if H.grad is not None:
            H.grad.zero_()
        logit.backward()

        grad = H.grad[0]  # [L,D]
        imp = torch.norm(grad, dim=-1).detach().cpu().numpy()  # [L]
        # optional mask
        imp = imp * batch["attn_mask"][0].cpu().numpy().astype(np.float32)

        # also get w_span (aligned “selected region”)
        w5 = pw["w5"][0].detach().cpu().numpy()
        w3 = pw["w3"][0].detach().cpu().numpy()

        # 4) alignment (fixed length vectors)
        aligned_w5.append(align_curve_by_se(w5, s5_hat, e5_hat, k=k, nbin=nbin))
        aligned_w3.append(align_curve_by_se(w3, s3_hat, e3_hat, k=k, nbin=nbin))
        aligned_ps5.append(align_curve_by_se(ps5, s5_hat, e5_hat, k=k, nbin=nbin))
        aligned_pe5.append(align_curve_by_se(pe5, s5_hat, e5_hat, k=k, nbin=nbin))
        aligned_ps3.append(align_curve_by_se(ps3, s3_hat, e3_hat, k=k, nbin=nbin))
        aligned_pe3.append(align_curve_by_se(pe3, s3_hat, e3_hat, k=k, nbin=nbin))

        # for importance, you asked “from 3pstart to 3pend附近” ——我们一样对齐两臂
        aligned_imp5.append(align_curve_by_se(imp, s5_hat, e5_hat, k=k, nbin=nbin))
        aligned_imp3.append(align_curve_by_se(imp, s3_hat, e3_hat, k=k, nbin=nbin))

        rows_meta.append({
            "id": batch["sample_ids"][0],
            "y_true": int(y.item()),
            "guide_arm_true": batch["guide_arm_true"][0],
            "star_arm_true": batch["star_arm_true"][0],
            "s5_hat": s5_hat, "e5_hat": e5_hat,
            "s3_hat": s3_hat, "e3_hat": e3_hat,
            "L": int(batch["attn_mask"][0].sum().item()),
        })

        n_done += 1

    # save npy/npz (recommended)
    np.save(outdir / "aligned_w5.npy", np.stack(aligned_w5, axis=0))
    np.save(outdir / "aligned_w3.npy", np.stack(aligned_w3, axis=0))
    np.save(outdir / "aligned_imp5.npy", np.stack(aligned_imp5, axis=0))
    np.save(outdir / "aligned_imp3.npy", np.stack(aligned_imp3, axis=0))
    np.save(outdir / "aligned_ps5.npy", np.stack(aligned_ps5, axis=0))
    np.save(outdir / "aligned_pe5.npy", np.stack(aligned_pe5, axis=0))
    np.save(outdir / "aligned_ps3.npy", np.stack(aligned_ps3, axis=0))
    np.save(outdir / "aligned_pe3.npy", np.stack(aligned_pe3, axis=0))

    (outdir / "meta.json").write_text(json.dumps(rows_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # also save mean curves for quick plotting
    def _save_mean(name: str, arr: np.ndarray):
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        x = np.concatenate([
            np.arange(-k, 0),
            np.linspace(0.0, 1.0, num=nbin, endpoint=True),
            np.arange(1, k+1)
        ]).astype(np.float32)
        out = np.stack([x, mean, std], axis=1)
        np.savetxt(outdir / f"mean_{name}.tsv", out, delimiter="\t", header="x\tmean\tstd", comments="")

    _save_mean("w5", np.stack(aligned_w5, axis=0))
    _save_mean("w3", np.stack(aligned_w3, axis=0))
    _save_mean("imp5", np.stack(aligned_imp5, axis=0))
    _save_mean("imp3", np.stack(aligned_imp3, axis=0))
    _save_mean("ps5", np.stack(aligned_ps5, axis=0))
    _save_mean("pe5", np.stack(aligned_pe5, axis=0))
    _save_mean("ps3", np.stack(aligned_ps3, axis=0))
    _save_mean("pe3", np.stack(aligned_pe3, axis=0))

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    outdir = Path(args.outdir)
    log = build_logger(outdir)
    device = torch.device(args.device)

    # ---- optional args (safe defaults even if parse_args not updated) ----
    early_stop = bool(getattr(args, "early_stop", False))
    patience = int(getattr(args, "patience", 5))
    min_delta = float(getattr(args, "min_delta", 0.0))

    # =========================
    # 1) load & split dataset
    # =========================
    explicit_mode = (args.train_json is not None) or (args.val_json is not None)

    if explicit_mode:
        if not args.train_json or not args.val_json:
            raise ValueError("Explicit split mode requires both --train-json and --val-json")
        train_items, train_stats = prepare_items_from_json(args.train_json, args.max_len, args.default_super_id)
        val_items, val_stats = prepare_items_from_json(args.val_json, args.max_len, args.default_super_id)
    else:
        if not args.pos_json:
            raise ValueError("Need either explicit split (--train-json/--val-json) or --pos-json")
        all_items, all_stats = prepare_items_from_json(args.pos_json, args.max_len, args.default_super_id)
        train_items, val_items = split_train_val(all_items, args.val_ratio, args.seed)

        # stats: for random split, keep the global filtering stats + split counts
        train_stats = dict(all_stats)
        train_stats["split_train_n"] = len(train_items)
        train_stats["split_val_n"] = len(val_items)
        val_stats = {"total_records": len(val_items), "kept": len(val_items)}

    if len(train_items) == 0 or len(val_items) == 0:
        raise RuntimeError(f"Empty split after filtering: train={len(train_items)} val={len(val_items)}")

    log("[train filter stats] " + json.dumps(train_stats, ensure_ascii=False))
    log("[val   filter stats] " + json.dumps(val_stats, ensure_ascii=False))

    # =========================
    # 2) dataloaders
    # =========================
    train_loader = DataLoader(
        GuideArmDataset(train_items),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_guide_arm,
    )
    val_loader = DataLoader(
        GuideArmDataset(val_items),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_guide_arm,
    )

    # =========================
    # 3) load frozen backbone
    # =========================
    ckpt = torch.load(args.backbone_ckpt, map_location=device)
    cfg_model = (ckpt.get("cfg", {}) or {}).get("model", None)
    if cfg_model is None:
        cfg_model = CFG_MODEL
        log("[warn] no cfg.model in checkpoint; fallback to modeling_rinal_min.CFG_MODEL")

    model = make_model_from_cfg(cfg_model, device=str(device))
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    log(f"[backbone] missing={len(missing)} unexpected={len(unexpected)}")

    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # =========================
    # 4) dry-run to infer head input dim
    # =========================
    dry = next(iter(train_loader))
    with torch.no_grad():
        h_tail, out_logits = extract_tail_repr(
            model,
            dry["hp_ids"].to(device),
            dry["st_ids"].to(device),
            dry["attn_mask"].to(device),
            dry["super_id"].to(device),
        )
        x_dry = build_pair_features(
            h_tail,
            out_logits,
            dry["attn_mask"].to(device),
            pool_mode=args.pool_mode,
        )
    d_in = int(x_dry.shape[-1])
    log(f"[head] pool_mode={args.pool_mode} d_in={d_in}")

    # =========================
    # 5) head/optim
    # =========================
    head = GuideArmHead(d_in=d_in, hidden=args.head_hidden, dropout=args.head_dropout).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    run_cfg = {
        "backbone_ckpt": args.backbone_ckpt,
        "pool_mode": args.pool_mode,
        "max_len": args.max_len,
        "head": {"d_in": d_in, "hidden": args.head_hidden, "dropout": args.head_dropout},
        "optim": {"lr": args.lr, "weight_decay": args.weight_decay},
        "train": {
            "epochs": args.epochs,
            "amp": args.amp,
            "save_best_by": args.save_best_by,
            "early_stop": early_stop,
            "patience": patience,
            "min_delta": min_delta,
        },
        "data": {
            "train_json": args.train_json,
            "val_json": args.val_json,
            "pos_json": args.pos_json,
            "val_ratio": args.val_ratio,
            "seed": args.seed,
            "default_super_id": args.default_super_id,
        },
    }

    best_path = outdir / "best_head.pth"
    last_path = outdir / "last_head.pth"
    metrics_path = outdir / "metrics.jsonl"
    val_pred_path = outdir / "val_pred.tsv"

    best_metric = -float("inf") if args.save_best_by in ("auroc", "auprc") else float("inf")
    best_rows: Optional[List[Dict[str, Any]]] = None
    bad_epochs = 0

    log(f"[train] lr={args.lr} wd={args.weight_decay} save_best_by={args.save_best_by} "
        f"early_stop={early_stop} patience={patience} min_delta={min_delta}")

    # =========================
    # 6) training loop
    # =========================
    for epoch in range(1, args.epochs + 1):
        head.train()
        train_losses: List[float] = []

        for batch in train_loader:
            hp_ids = batch["hp_ids"].to(device, non_blocking=True)
            st_ids = batch["st_ids"].to(device, non_blocking=True)
            attn = batch["attn_mask"].to(device, non_blocking=True)
            sid = batch["super_id"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)

            # frozen backbone feature extraction
            with torch.no_grad():
                h_tail, out_logits = extract_tail_repr(model, hp_ids, st_ids, attn, sid)
                x = build_pair_features(h_tail, out_logits, attn, pool_mode=args.pool_mode).detach()

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                logits = head(x)
                loss = loss_fn(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().cpu().item()))

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")

        val_loss, val_report, val_rows = evaluate(
            model=model,
            head=head,
            loader=val_loader,
            device=device,
            pool_mode=args.pool_mode,
            amp=args.amp,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **val_report,
        }

        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        log(
            f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
            f"AUROC={val_report['AUROC']:.4f} AUPRC={val_report['AUPRC']:.4f} "
            f"ACC={val_report['ACC']:.4f} BalACC={val_report['BalACC']:.4f} MCC={val_report['MCC']:.4f}"
        )

        # ---- decide if improved (with min_delta) ----
        if args.save_best_by == "loss":
            current = float(val_loss)
            is_better = (not math.isnan(current)) and (current < (best_metric - min_delta))
        elif args.save_best_by == "auprc":
            current = float(val_report["AUPRC"])
            is_better = (not math.isnan(current)) and (current > (best_metric + min_delta))
        else:
            current = float(val_report["AUROC"])
            is_better = (not math.isnan(current)) and (current > (best_metric + min_delta))

        # ---- always save last ----
        save_head_checkpoint(
            path=last_path,
            head=head,
            cfg=run_cfg,
            backbone_ckpt=args.backbone_ckpt,
            epoch=epoch,
            metrics=row,
        )

        # ---- save best & update early stop counter ----
        if is_better:
            best_metric = current
            best_rows = val_rows
            bad_epochs = 0
            save_head_checkpoint(
                path=best_path,
                head=head,
                cfg=run_cfg,
                backbone_ckpt=args.backbone_ckpt,
                epoch=epoch,
                metrics=row,
            )
            log(f"[best] epoch={epoch} by={args.save_best_by} value={current:.6f}")
        else:
            bad_epochs += 1

        if early_stop and bad_epochs >= patience:
            log(f"[early_stop] no improvement for {bad_epochs} epochs. "
                f"best({args.save_best_by})={best_metric:.6f}. stop at epoch={epoch}")
            break

    # =========================
    # 7) save val predictions for best epoch
    # =========================
    if args.save_val_pred and best_rows is not None:
        with val_pred_path.open("w", encoding="utf-8") as f:
            f.write("id\ty_true\tprob\tlogit\tguide_arm_true\tstar_arm_true\n")
            for r in best_rows:
                f.write(
                    f"{r['id']}\t{r['y_true']}\t{r['prob']:.8f}\t{r['logit']:.8f}\t"
                    f"{r['guide_arm_true']}\t{r['star_arm_true']}\n"
                )
        log(f"saved: {val_pred_path}")



    # ===== 8) explainability export (span_only) =====
    if args.explain:
        explain_dir = outdir / "explain_span_only"

    # 1) 先加载 best head（关键）
        best_path = outdir / "best_head.pth"
        if best_path.exists():
            payload = torch.load(best_path, map_location="cpu")
            head.load_state_dict(payload["head"], strict=True)
            head.eval()
            log(f"[explain] loaded best head from {best_path} (epoch={payload.get('epoch', 'NA')})")
        else:
            log(f"[explain][WARN] best_head.pth not found, fallback to current head weights")

       # 2) 用 batch_size=1 的 val loader 做梯度（每条样本独立）
        val_loader_explain = DataLoader(
        GuideArmDataset(val_items),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_guide_arm,
    )

        export_explanations_span_only(
        model=model,
        head=head,
        loader=val_loader_explain,
        device=device,
        outdir=explain_dir,
        k=args.align_k,
        nbin=args.align_nbin,
        max_n=args.explain_max_n,
        amp=args.amp,
    )
        log(f"[explain] saved to {explain_dir}")


if __name__ == "__main__":
    main()
