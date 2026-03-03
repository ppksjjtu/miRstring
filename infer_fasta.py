#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, subprocess
from typing import List, Tuple, Dict, Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from modeling_rinal_min import CFG_MODEL, load_model_checkpoint  # 你精简后的模型文件

# ===== vocab（要和训练一致）=====
NUC_VOCAB = {"A": 1, "C": 2, "G": 3, "U": 4, "N": 5}   # 0=PAD
STRUCT_VOCAB = {".": 1, "(": 2, ")": 3}                # 0=PAD


def read_fasta(path: str) -> List[Tuple[str, str]]:
    """return [(id, seq), ...]"""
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
    out = []
    for ch in seq:
        out.append(ch if ch in ("A", "C", "G", "U") else "N")
    return "".join(out)


def encode_seq(seq: str) -> List[int]:
    seq = norm_seq(seq)
    return [NUC_VOCAB.get(ch, 5) for ch in seq]


def encode_struct(st: str, L: int) -> List[int]:
    st = "".join(ch for ch in (st or "") if ch in ".()")
    if len(st) != L:
        st = "." * L
    return [STRUCT_VOCAB.get(ch, 1) for ch in st]


def fold_rna(seq: str) -> str:
    """
    A 方案：自动 fold
    优先用 ViennaRNA python binding (import RNA)，没有则尝试 RNAfold 命令。
    """
    seq = norm_seq(seq)
    if not seq:
        return ""

    # 1) python binding（推荐）
    try:
        import RNA  # conda-forge viennarna
        st, _ = RNA.fold(seq)
        if len(st) == len(seq):
            return st
    except Exception:
        pass

    # 2) RNAfold binary fallback
    try:
        p = subprocess.run(
            ["RNAfold", "--noPS"],
            input=(seq + "\n").encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        lines = p.stdout.decode("utf-8", errors="ignore").strip().splitlines()
        if len(lines) >= 2:
            st = lines[1].split()[0].strip()
            if len(st) == len(seq):
                return st
    except Exception:
        pass

    # 3) 最后兜底：全点（能跑但效果可能差）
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
    masked = logits.masked_fill(~attn_mask, neg)
    return masked.argmax(dim=1)


@torch.no_grad()
def pick_prob(logits: torch.Tensor, attn_mask: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    neg = logits.new_full((), -1e4)
    masked = logits.masked_fill(~attn_mask, neg)
    prob = F.softmax(masked, dim=1)
    return prob.gather(1, idx[:, None]).squeeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--super_id", type=int, required=True, help="用户必须提供：0/1/2/3")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=1022, help="ERNIE-RNA 常见上限（超长跳过/截断自行决定）")
    args = ap.parse_args()

    device = torch.device(args.device)

    # load model
    model = load_model_checkpoint(args.ckpt, cfg_model=CFG_MODEL, device=str(device))
    model.eval()

    recs = read_fasta(args.fasta)
    results = {}

    buf_items, buf_meta = [], []

    def flush():
        nonlocal buf_items, buf_meta
        if not buf_items:
            return

        hp, st, attn = pad_batch(buf_items, device)
        sid = torch.full((hp.size(0),), int(args.super_id), dtype=torch.long, device=device)

        out = model(hp, st, attn, super_id=sid)  # out: dict("start5","end5","start3","end3")

        s5 = argmax_pos(out["start5"], attn)
        e5 = argmax_pos(out["end5"],   attn)
        s3 = argmax_pos(out["start3"], attn)
        e3 = argmax_pos(out["end3"],   attn)

        p_s5 = pick_prob(out["start5"], attn, s5)
        p_e5 = pick_prob(out["end5"],   attn, e5)
        p_s3 = pick_prob(out["start3"], attn, s3)
        p_e3 = pick_prob(out["end3"],   attn, e3)

        for i, meta in enumerate(buf_meta):
            rid = meta["id"]
            seq = meta["seq"]
            stx = meta["struct"]
            L = len(seq)

            s5i, e5i = int(s5[i]), int(e5[i])
            s3i, e3i = int(s3[i]), int(e3[i])

            seg5 = seq[s5i:e5i+1] if (0 <= s5i <= e5i < L) else ""
            seg3 = seq[s3i:e3i+1] if (0 <= s3i <= e3i < L) else ""

            results[rid] = {
                "id": rid,
                "length": L,
                "super_id": int(args.super_id),
                "pri_seq": seq,
                "pri_structure": stx,
                "pred": {"s5": s5i, "e5": e5i, "s3": s3i, "e3": e3i},
                "pred_prob": {"s5": float(p_s5[i]), "e5": float(p_e5[i]), "s3": float(p_s3[i]), "e3": float(p_e3[i])},
                "pred_seq": {"mature_5p": seg5, "mature_3p": seg3},
            }

        buf_items, buf_meta = [], []

    for rid, raw in tqdm(recs, desc="fold+infer"):
        seq = norm_seq(raw)
        if not seq:
            continue
        if len(seq) > args.max_len:
            # 你也可以改成截断，但一般 hairpin 截断会影响结构/预测
            continue

        struct = fold_rna(seq)

        buf_items.append({
            "L": len(seq),
            "hp_ids": encode_seq(seq),
            "st_ids": encode_struct(struct, len(seq)),
        })
        buf_meta.append({"id": rid, "seq": seq, "struct": struct})

        if len(buf_items) >= args.batch_size:
            flush()

    flush()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[done] wrote {len(results)} records -> {args.out}")


if __name__ == "__main__":
    main()
