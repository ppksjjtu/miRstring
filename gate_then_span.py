#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""gate_then_span.py

1) Read input FASTA (one or many sequences)
2) Run RNAfold (ViennaRNA) to get dot-bracket structure for each sequence
3) Run your trained binary gate head on top of a *frozen* span backbone to get prob(pre-miRNA)
4) Keep sequences with prob >= threshold, write accepted.fasta / rejected.fasta
5) Optionally run your span inference command (e.g. infer_fasta.py) on accepted.fasta

Requirements:
- Your binary gate training artifacts in the same folder:
  - modeling_rinal_min.py
  - utils_premirna_binary.py
  - a trained precursor/gate head checkpoint (best_head_qua.pth)
- ViennaRNA available either as:
  - Python module `RNA` (preferred), OR
  - CLI binary `RNAfold` in PATH

Notes:
- This script *does not* change any of your backbone/span model parameters.
- Folding uses a replacement for ambiguous bases (default: N->A) to avoid RNAfold errors.
"""

import os
import sys
import csv
import shlex
import argparse
import subprocess
from pathlib import Path

DEFAULT_BACKBONE_CKPT = "checkpoints/best_model.pth"
DEFAULT_HEAD_CKPT = "checkpoints/best_head_qua.pth"
DEFAULT_GUIDE_HEAD_CKPT = "checkpoints/best_head_guide.pth"
DEFAULT_SPAN_OUT = "span.json"
from typing import List, Tuple, Dict, Optional

import torch
from contextlib import nullcontext

from modeling_rinal_min import CFG_MODEL, load_model_checkpoint
from utils_premirna_binary import (
    read_fasta,
    write_fasta,
    norm_seq,
    encode_seq,
    encode_struct,
    SampleItem,
    pad_batch,
    masked_mean,
    extract_shared_repr,
    ClassifierHead,
)


# -----------------------------
# RNAfold helpers
# -----------------------------

def _replace_for_folding(seq: str, replace_n: str = "A") -> str:
    """ViennaRNA/RNAfold may choke on Ns/ambiguous bases; replace them for folding only."""
    if not seq:
        return seq
    rep = (replace_n or "A").upper()
    if rep not in "ACGU":
        rep = "A"
    out = []
    for ch in seq:
        if ch in "ACGU":
            out.append(ch)
        elif ch == "N":
            out.append(rep)
        else:
            out.append(rep)
    return "".join(out)


def fold_rna_viennarna(seq: str) -> Tuple[str, float]:
    """Fold using ViennaRNA Python bindings. Returns (dotbracket, mfe)."""
    import RNA  # type: ignore

    # RNA.fold exists in ViennaRNA python
    struct, mfe = RNA.fold(seq)
    return struct, float(mfe)


def fold_rna_cmd(seq: str, rnafold_bin: str = "RNAfold") -> Tuple[str, float]:
    """Fold using RNAfold CLI. Returns (dotbracket, mfe)."""
    cmd = [rnafold_bin, "--noPS"]
    p = subprocess.run(
        cmd,
        input=(seq + "\n"),
        text=True,
        capture_output=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"RNAfold failed (code={p.returncode}): {p.stderr.strip()}")

    # Typical output:
    #   SEQ
    #   ....(((...))).... (-3.40)
    lines = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise RuntimeError(f"RNAfold output too short: {p.stdout!r}")

    # structure line is usually the last line
    struct_line = lines[-1]
    struct = struct_line.split()[0]

    mfe = 0.0
    if "(" in struct_line and ")" in struct_line:
        try:
            mfe_str = struct_line[struct_line.rfind("(") + 1 : struct_line.rfind(")")]
            mfe = float(mfe_str)
        except Exception:
            mfe = 0.0
    return struct, mfe


def fold_records(
    recs: List[Tuple[str, str]],
    backend: str = "auto",
    rnafold_bin: str = "RNAfold",
    replace_n: str = "A",
) -> Dict[str, Tuple[str, float]]:
    """Fold all records, return dict id -> (struct, mfe)."""
    out: Dict[str, Tuple[str, float]] = {}

    use_py = False
    if backend in ("auto", "python"):
        try:
            import RNA  # noqa: F401
            use_py = True
        except Exception:
            use_py = False

    if backend == "python" and not use_py:
        raise RuntimeError("backend=python requested but ViennaRNA python module `RNA` is not available")

    if backend == "cmd" or (backend == "auto" and not use_py):
        # sanity check for RNAfold
        try:
            subprocess.run([rnafold_bin, "--version"], capture_output=True, text=True)
        except Exception as e:
            raise RuntimeError(f"Cannot run {rnafold_bin!r}. Is ViennaRNA installed and RNAfold in PATH? ({e})")

    for rid, seq in recs:
        s_norm = norm_seq(seq)
        s_fold = _replace_for_folding(s_norm, replace_n=replace_n)
        if not s_fold:
            out[rid] = ("", 0.0)
            continue

        try:
            if use_py:
                struct, mfe = fold_rna_viennarna(s_fold)
            else:
                struct, mfe = fold_rna_cmd(s_fold, rnafold_bin=rnafold_bin)
        except Exception as e:
            # fallback: all dots
            struct, mfe = ("." * len(s_fold), 0.0)
            print(f"[WARN] RNAfold failed for {rid}: {e}. Fallback to all-dots.", file=sys.stderr)

        # Ensure length match
        if len(struct) != len(s_norm):
            # try to coerce
            if len(struct) > len(s_norm):
                struct = struct[: len(s_norm)]
            else:
                struct = struct + ("." * (len(s_norm) - len(struct)))

        out[rid] = (struct, mfe)

    return out


# -----------------------------
# Gate inference
# -----------------------------

@torch.no_grad()
def gate_infer(
    backbone,
    head: torch.nn.Module,
    items: List[SampleItem],
    device: str = "cuda",
    amp: bool = False,
    batch_size: int = 64,
) -> List[Tuple[str, int, float, float]]:
    """Return list of (id, length, prob, logit)."""
    dev = torch.device(device)
    backbone.to(dev).eval()
    head.to(dev).eval()

    amp_ctx = torch.cuda.amp.autocast if (amp and dev.type == "cuda") else nullcontext

    rows: List[Tuple[str, int, float, float]] = []
    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        hp_ids, st_ids, attn_mask, _, ids = pad_batch(batch, device=str(dev))

        with amp_ctx():
            z = extract_shared_repr(backbone, hp_ids, st_ids, attn_mask)
            pooled = masked_mean(z, attn_mask)
            logits = head(pooled).squeeze(-1)

        probs = torch.sigmoid(logits).detach().cpu()
        logits_cpu = logits.detach().cpu()
        for j, rid in enumerate(ids):
            L = int(attn_mask[j].sum().item())
            rows.append((rid, L, float(probs[j].item()), float(logits_cpu[j].item())))

    return rows


def save_gate_tsv(rows: List[Tuple[str, int, float, float]], path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "length", "probability", "logit"])
        for rid, L, p, logit in rows:
            w.writerow([rid, L, f"{p:.6f}", f"{logit:.6f}"])


def run_shell(cmd_str: str, check: bool = True):
    print("[SHELL]", cmd_str)
    return subprocess.run(cmd_str, shell=True, check=check)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--fasta", required=True, help="input fasta (one or many sequences)")
    ap.add_argument("--backbone-ckpt", default=DEFAULT_BACKBONE_CKPT, help=f"span backbone checkpoint (default: {DEFAULT_BACKBONE_CKPT})")
    ap.add_argument("--head-ckpt", default=DEFAULT_HEAD_CKPT, help=f"trained precursor/gate head checkpoint (default: {DEFAULT_HEAD_CKPT})")
    ap.add_argument("--guide-head-ckpt", default=DEFAULT_GUIDE_HEAD_CKPT, help=f"guide arm head checkpoint used by the default span command (default: {DEFAULT_GUIDE_HEAD_CKPT})")

    ap.add_argument("--outdir", default="gate_then_span_out", help="output directory")
    ap.add_argument("--device", default="cuda", help="cuda|cpu")
    ap.add_argument("--amp", action="store_true", help="use AMP for gate inference (cuda only)")
    ap.add_argument("--threshold", type=float, default=0.5, help="gate threshold on prob(pre-miRNA)")
    ap.add_argument("--batch-size", type=int, default=64, help="batch size for gate inference")
    ap.add_argument("--max-len", type=int, default=250, help="truncate sequences longer than this")
    ap.add_argument("--no-span", action="store_true", help="run gate only and skip span inference")

    # RNAfold options
    ap.add_argument("--fold-backend", default="auto", choices=["auto", "python", "cmd"],
                    help="use ViennaRNA python bindings or RNAfold CLI")
    ap.add_argument("--rnafold-bin", default="RNAfold", help="RNAfold binary name/path if backend uses cmd")
    ap.add_argument("--fold-replace-n", default="A", help="replace N/ambiguous bases with this base for folding")
    ap.add_argument("--save-folded", action="store_true", help="save folded seq/struct/mfe to outdir/folded.tsv")

    # span-cmd: a shell command template to run span inference on accepted.fasta
    # available placeholders: {fasta} {outdir} {backbone_ckpt} {guide_head_ckpt}
    ap.add_argument(
        "--span-cmd",
        default="",
        help=(
            "shell command template to run span inference when pass gate. "
            "Use placeholders: {fasta} {outdir} {backbone_ckpt} {guide_head_ckpt}. "
            "If omitted, runs infer_fasta.py with the default backbone checkpoint."
        ),
    )

    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 0) Load fasta
    recs_raw = read_fasta(args.fasta)
    if not recs_raw:
        print(f"[ERROR] empty fasta: {args.fasta}", file=sys.stderr)
        return 2

    # normalize + truncate
    recs: List[Tuple[str, str]] = []
    for rid, seq in recs_raw:
        s = norm_seq(seq)
        if args.max_len and len(s) > args.max_len:
            s = s[: args.max_len]
        recs.append((rid, s))

    # 1) RNAfold -> structures
    folds = fold_records(
        recs,
        backend=args.fold_backend,
        rnafold_bin=args.rnafold_bin,
        replace_n=args.fold_replace_n,
    )

    if args.save_folded:
        folded_tsv = outdir / "folded.tsv"
        with open(folded_tsv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["id", "seq", "struct", "mfe"])
            for rid, seq in recs:
                struct, mfe = folds.get(rid, ("." * len(seq), 0.0))
                w.writerow([rid, seq, struct, f"{mfe:.4f}"])
        print(f"[saved] {folded_tsv}")

    # 2) Build SampleItems for gate
    items: List[SampleItem] = []
    for rid, seq in recs:
        struct, _mfe = folds.get(rid, ("." * len(seq), 0.0))
        struct = struct if struct else ("." * len(seq))
        hp = encode_seq(seq)
        st = encode_struct(struct, length=len(seq))
       
        items.append(SampleItem(
            sample_id=str(rid),
            hp_ids=hp,
            st_ids=st,
            label=0,
            ))

    # 3) Load backbone + head
    required_ckpts = [("--backbone-ckpt", args.backbone_ckpt), ("--head-ckpt", args.head_ckpt)]
    if not args.no_span:
        required_ckpts.append(("--guide-head-ckpt", args.guide_head_ckpt))
    for ckpt_arg, ckpt_path in required_ckpts:
        if not Path(ckpt_path).is_file():
            raise FileNotFoundError(
                f"{ckpt_arg} not found: {ckpt_path}. "
                "Place best_model.pth, best_head_qua.pth, and best_head_guide.pth under checkpoints/ or pass explicit paths."
            )

    backbone = load_model_checkpoint(args.backbone_ckpt, CFG_MODEL, device=args.device)

    payload = torch.load(args.head_ckpt, map_location="cpu")
    if "head" not in payload or "cfg" not in payload:
        raise RuntimeError(f"Unexpected head checkpoint format: keys={list(payload.keys())}")

    d_in = int(getattr(backbone.fuser, "out_dim", 0) or 0)
    if d_in <= 0:
        # fallback: try to infer from a dummy forward
        d_in = 256
        print("[WARN] cannot read backbone.fuser.out_dim; fallback d_in=256", file=sys.stderr)

    head_hidden = int(payload["cfg"].get("head_hidden", 256))
    head_dropout = float(payload["cfg"].get("head_dropout", 0.2))
    head = ClassifierHead(d_in=d_in, hidden=head_hidden, dropout=head_dropout)
    head.load_state_dict(payload["head"], strict=True)

    # 4) Gate inference
    rows = gate_infer(
        backbone,
        head,
        items,
        device=args.device,
        amp=args.amp,
        batch_size=args.batch_size,
    )

    gate_tsv = outdir / "gate.tsv"
    save_gate_tsv(rows, str(gate_tsv))
    print(f"[saved] {gate_tsv}")

    probs = {rid: p for (rid, _L, p, _logit) in rows}

    kept: List[Tuple[str, str]] = []
    rejected: List[Tuple[str, str]] = []
    for rid, seq in recs:
        p = probs.get(rid, None)
        if p is None or p < args.threshold:
            rejected.append((rid, seq))
        else:
            kept.append((rid, seq))

    print(f"[GATE] total={len(recs)} kept={len(kept)} rejected={len(rejected)} threshold={args.threshold}")

    if rejected:
        write_fasta(rejected, str(outdir / "rejected.fasta"))

    if not kept:
        if len(recs) == 1:
            rid = recs[0][0]
            p = probs.get(rid, float("nan"))
            print(
                f"[WARNING] {rid}: prob(pre-miRNA)={p:.4f} < {args.threshold}. "
                f"This sequence is unlikely to be a pre-miRNA. Stop.",
                file=sys.stderr,
            )
        else:
            print(f"[WARNING] No sequence passed gate (threshold={args.threshold}). Stop.", file=sys.stderr)
        return 2

    accepted_fa = outdir / "accepted.fasta"
    write_fasta(kept, str(accepted_fa))

    # 5) run span inference
    if args.no_span:
        print("[NOTE] --no-span set. Gate finished, but span inference was skipped.")
        print(f"       accepted_fasta={accepted_fa}")
        return 0

    span_template = args.span_cmd.strip() or (
        f"python infer_fasta.py --ckpt {{backbone_ckpt}} --fasta {{fasta}} --out {{outdir}}/{DEFAULT_SPAN_OUT} "
        "--device {device} --batch_size {batch_size} --guide_head_ckpt {guide_head_ckpt}"
    )
    cmd = span_template.format(
        fasta=str(accepted_fa),
        outdir=str(outdir),
        backbone_ckpt=str(args.backbone_ckpt),
        guide_head_ckpt=str(args.guide_head_ckpt),
        device=str(args.device),
        batch_size=str(args.batch_size),
    )
    run_shell(cmd, check=True)
    print(f"[DONE] span inference finished. accepted_fasta={accepted_fa}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
