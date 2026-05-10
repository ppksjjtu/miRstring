#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, subprocess
from pathlib import Path
from typing import List, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from modeling_rinal_min import CFG_MODEL, load_model_checkpoint

DEFAULT_CKPT = "checkpoints/best_model.pth"
DEFAULT_GUIDE_HEAD_CKPT = "checkpoints/best_head_guide.pth"

NUC_VOCAB = {"A": 1, "C": 2, "G": 3, "U": 4, "N": 5}
STRUCT_VOCAB = {".": 1, "(": 2, ")": 3}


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


def read_fasta(path: str) -> List[Tuple[str, str]]:
    recs = []
    rid, seq_chunks = None, []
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


def norm_seq(seq: str) -> str:
    seq = (seq or "").strip().upper().replace("T", "U")
    return "".join(ch if ch in ("A", "C", "G", "U") else "N" for ch in seq)


def encode_seq(seq: str) -> List[int]:
    return [NUC_VOCAB.get(ch, 5) for ch in norm_seq(seq)]


def encode_struct(st: str, L: int) -> List[int]:
    st = "".join(ch for ch in (st or "") if ch in ".()")
    if len(st) != L:
        st = "." * L
    return [STRUCT_VOCAB.get(ch, 1) for ch in st]


def fold_rna(seq: str) -> str:
    seq = norm_seq(seq)
    if not seq:
        return ""
    try:
        import RNA
        st, _ = RNA.fold(seq)
        if len(st) == len(seq):
            return st
    except Exception:
        pass
    try:
        p = subprocess.run(["RNAfold", "--noPS"], input=(seq + "\n").encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        lines = p.stdout.decode(errors="ignore").strip().splitlines()
        if len(lines) >= 2:
            st = lines[1].split()[0].strip()
            if len(st) == len(seq):
                return st
    except Exception:
        pass
    return "." * len(seq)


def pad_batch(items: List[Dict[str, Any]], device: torch.device):
    T = max(x["L"] for x in items)
    B = len(items)
    hp = torch.zeros((B, T), dtype=torch.long)
    st = torch.zeros((B, T), dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.bool)
    for i, x in enumerate(items):
        L = x["L"]
        hp[i, :L] = torch.tensor(x["hp_ids"], dtype=torch.long)
        st[i, :L] = torch.tensor(x["st_ids"], dtype=torch.long)
        mask[i, :L] = True
    return hp.to(device), st.to(device), mask.to(device)


@torch.no_grad()
def argmax_pos(logits: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    neg = logits.new_full((), -1e4)
    return logits.masked_fill(~attn_mask, neg).argmax(dim=1)


@torch.no_grad()
def pick_prob(logits: torch.Tensor, attn_mask: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    neg = logits.new_full((), -1e4)
    prob = F.softmax(logits.masked_fill(~attn_mask, neg), dim=1)
    return prob.gather(1, idx[:, None]).squeeze(1)


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    probs = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=dim)
    probs = probs * mask.to(probs.dtype)
    return probs / probs.sum(dim=dim, keepdim=True).clamp(min=1e-12)


def pooled_span_repr(h_tail: torch.Tensor, p_start: torch.Tensor, p_end: torch.Tensor, attn_mask: torch.Tensor):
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
    return h_span, h_start, h_end


def build_pair_features(h_tail: torch.Tensor, out_logits: Dict[str, torch.Tensor], attn_mask: torch.Tensor, pool_mode: str):
    p_s5 = masked_softmax(out_logits["start5"], attn_mask)
    p_e5 = masked_softmax(out_logits["end5"], attn_mask)
    p_s3 = masked_softmax(out_logits["start3"], attn_mask)
    p_e3 = masked_softmax(out_logits["end3"], attn_mask)
    h5_span, h5_start, h5_end = pooled_span_repr(h_tail, p_s5, p_e5, attn_mask)
    h3_span, h3_start, h3_end = pooled_span_repr(h_tail, p_s3, p_e3, attn_mask)
    if pool_mode == "span_only":
        arm5, arm3 = h5_span, h3_span
    else:
        arm5 = torch.cat([h5_span, h5_start, h5_end], dim=-1)
        arm3 = torch.cat([h3_span, h3_start, h3_end], dim=-1)
    return torch.cat([arm5, arm3, arm5 - arm3, arm5 * arm3], dim=-1)


def _resolve_tail_modules(model: nn.Module):
    if hasattr(model, "tails") and isinstance(model.tails, nn.ModuleList):
        return list(model.tails), list(range(len(model.tails)))
    discovered = []
    for name, mod in model.named_modules():
        if "tail" in name.lower() and mod is not model:
            cid = -1
            for p in reversed(name.replace("[", ".").replace("]", "").split(".")):
                if p.isdigit():
                    cid = int(p)
                    break
            discovered.append((cid, mod))
    if not discovered:
        raise RuntimeError("Cannot find tail encoder modules.")
    return [x[1] for x in discovered], [x[0] for x in discovered]


def extract_tail_repr(model: nn.Module, hp_ids: torch.Tensor, st_ids: torch.Tensor, attn_mask: torch.Tensor, super_id: torch.Tensor):
    tail_modules, tail_cids = _resolve_tail_modules(model)
    captured = {}
    hooks = []
    for tail_mod, cid in zip(tail_modules, tail_cids):
        def _make_hook(c):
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
    first = next(iter(captured.values()))
    B, T = hp_ids.shape
    D = int(first.shape[-1])
    h_tail = first.new_zeros((B, T, D))
    for cid in super_id.unique().tolist():
        m = super_id == int(cid)
        if int(cid) in captured:
            h_tail[m] = captured[int(cid)]
        elif -1 in captured and captured[-1].shape[0] == int(m.sum().item()):
            h_tail[m] = captured[-1]
        else:
            raise RuntimeError(f"No captured tail output for super_id={int(cid)}")
    out_detached = {k: v.detach() for k, v in out.items() if isinstance(v, torch.Tensor)}
    return h_tail.detach(), out_detached


def load_guide_head(guide_head_ckpt: str, device: torch.device):
    payload = torch.load(guide_head_ckpt, map_location=device)
    cfg = payload.get("cfg", {}) if isinstance(payload, dict) else {}
    d_in = int(cfg.get("d_in"))
    hidden = int(cfg.get("head_hidden", 256))
    dropout = float(cfg.get("head_dropout", 0.2))
    pool_mode = str(cfg.get("pool_mode", "mixed"))
    head = GuideArmHead(d_in=d_in, hidden=hidden, dropout=dropout).to(device)
    state = payload["head"] if isinstance(payload, dict) and "head" in payload else payload
    head.load_state_dict(state, strict=True)
    head.eval()
    return head, pool_mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help=f"model checkpoint (default: {DEFAULT_CKPT})")
    ap.add_argument("--guide_head_ckpt", default=DEFAULT_GUIDE_HEAD_CKPT, help=f"guide arm head checkpoint (default: {DEFAULT_GUIDE_HEAD_CKPT})")
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--super_id", type=int, default=0, help="model super_id / crop id (default: 0)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=1022)
    args = ap.parse_args()

    if not Path(args.ckpt).is_file():
        raise FileNotFoundError(
            f"--ckpt not found: {args.ckpt}. "
            "Place best_model.pth under checkpoints/ or pass an explicit path."
        )
    if args.guide_head_ckpt and not Path(args.guide_head_ckpt).is_file():
        raise FileNotFoundError(
            f"--guide_head_ckpt not found: {args.guide_head_ckpt}. "
            "Place best_head_guide.pth under checkpoints/ or pass an explicit path."
        )
    device = torch.device(args.device)
    model = load_model_checkpoint(args.ckpt, cfg_model=CFG_MODEL, device=str(device))
    model.eval()

    guide_head, guide_pool_mode = (None, None)
    if args.guide_head_ckpt:
        guide_head, guide_pool_mode = load_guide_head(args.guide_head_ckpt, device)

    recs = read_fasta(args.fasta)
    results, buf_items, buf_meta = {}, [], []

    def flush():
        nonlocal buf_items, buf_meta
        if not buf_items:
            return
        hp, st, attn = pad_batch(buf_items, device)
        sid = torch.full((hp.size(0),), int(args.super_id), dtype=torch.long, device=device)
        h_tail, out = extract_tail_repr(model, hp, st, attn, sid)

        s5, e5 = argmax_pos(out["start5"], attn), argmax_pos(out["end5"], attn)
        s3, e3 = argmax_pos(out["start3"], attn), argmax_pos(out["end3"], attn)
        p_s5, p_e5 = pick_prob(out["start5"], attn, s5), pick_prob(out["end5"], attn, e5)
        p_s3, p_e3 = pick_prob(out["start3"], attn, s3), pick_prob(out["end3"], attn, e3)

        guide_prob = None
        if guide_head is not None:
            x = build_pair_features(h_tail, out, attn, pool_mode=guide_pool_mode)
            guide_prob = torch.sigmoid(guide_head(x))

        for i, meta in enumerate(buf_meta):
            rid, seq, stx = meta["id"], meta["seq"], meta["struct"]
            L = len(seq)
            s5i, e5i, s3i, e3i = int(s5[i]), int(e5[i]), int(s3[i]), int(e3[i])
            seg5 = seq[s5i:e5i+1] if (0 <= s5i <= e5i < L) else ""
            seg3 = seq[s3i:e3i+1] if (0 <= s3i <= e3i < L) else ""
            row = {
                "id": rid, "length": L, "super_id": int(args.super_id),
                "pri_seq": seq, "pri_structure": stx,
                "pred": {"s5": s5i, "e5": e5i, "s3": s3i, "e3": e3i},
                "pred_prob": {"s5": float(p_s5[i]), "e5": float(p_e5[i]), "s3": float(p_s3[i]), "e3": float(p_e3[i])},
                "pred_seq": {"mature_5p": seg5, "mature_3p": seg3},
            }
            if guide_prob is not None:
                p5 = float(guide_prob[i])
                row["guide_pred"] = {
                    "guide_is_5p_prob": p5,
                    "guide_is_3p_prob": 1.0 - p5,
                    "guide_arm": "5p" if p5 >= 0.5 else "3p",
                    "star_arm": "3p" if p5 >= 0.5 else "5p",
                    "guide_seq": seg5 if p5 >= 0.5 else seg3,
                    "star_seq": seg3 if p5 >= 0.5 else seg5,
                }
            results[rid] = row
        buf_items, buf_meta = [], []

    for rid, raw in tqdm(recs, desc="fold+infer"):
        seq = norm_seq(raw)
        if not seq or len(seq) > args.max_len:
            continue
        struct = fold_rna(seq)
        buf_items.append({"L": len(seq), "hp_ids": encode_seq(seq), "st_ids": encode_struct(struct, len(seq))})
        buf_meta.append({"id": rid, "seq": seq, "struct": struct})
        if len(buf_items) >= args.batch_size:
            flush()
    flush()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[done] wrote {len(results)} records -> {args.out}")


if __name__ == "__main__":
    main()
