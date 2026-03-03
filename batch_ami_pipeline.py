#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import itertools
import json
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import logging


# =========================
# Logging
# =========================
def setup_logger(log_file: str) -> logging.Logger:
    logger = logging.getLogger("ami_batch")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    # file
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)
    logger.addHandler(fh)

    # console
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)
    logger.addHandler(ch)

    return logger


# =========================
# Basic helpers
# =========================
def norm_rna(s: str) -> str:
    s = (s or "").strip().upper().replace("T", "U")
    out = []
    for ch in s:
        out.append(ch if ch in "ACGUN" else "N")
    return "".join(out)


def parse_dotbracket(db: str) -> List[int]:
    """
    dot-bracket -> pair_map
    pair_map[i] = j if i paired with j else -1
    """
    db = (db or "").strip()
    st = []
    pair = [-1] * len(db)
    for i, ch in enumerate(db):
        if ch == "(":
            st.append(i)
        elif ch == ")":
            if not st:
                continue
            j = st.pop()
            pair[i] = j
            pair[j] = i
    return pair


def find_all_occurrences(seq: str, sub: str) -> List[int]:
    res = []
    i = 0
    while True:
        j = seq.find(sub, i)
        if j < 0:
            break
        res.append(j)
        i = j + 1
    return res


def choose_best_occurrence(pri_seq: str, pri_struct: str, sub: str) -> Optional[int]:
    """
    sub 在 pri_seq 可能多处出现：用结构信息选最合理位置
    评分：paired_count 越多越好（mature 通常处在配对茎区）
    """
    pri_seq = norm_rna(pri_seq)
    pri_struct = (pri_struct or "").strip()
    sub = norm_rna(sub)

    occ = find_all_occurrences(pri_seq, sub)
    if not occ:
        return None
    if len(occ) == 1:
        return occ[0]

    pair_map = parse_dotbracket(pri_struct)
    L = len(sub)
    best = None
    best_score = (-1, -10**9)  # (paired_count, -start)
    for s in occ:
        paired = 0
        for i in range(s, s + L):
            if 0 <= i < len(pair_map) and pair_map[i] != -1:
                paired += 1
        score = (paired, -s)
        if score > best_score:
            best_score = score
            best = s
    return best


def safe_add_key(d: Dict[str, Any], base_key: str, value: Any) -> str:
    if base_key not in d:
        d[base_key] = value
        return base_key
    i = 1
    while f"{base_key}_{i}" in d:
        i += 1
    k = f"{base_key}_{i}"
    d[k] = value
    return k


# =========================
# Strict Watson-Crick only (NO wobble)
# =========================
WC_COMP = {
    "A": "U",
    "U": "A",
    "G": "C",
    "C": "G",
}

def strict_complement_for(guide_base: str, other_orig: str) -> str:
    """
    只允许 A-U / G-C。
    - guide_base ∈ {A,U,G,C} -> 返回其互补碱基
    - guide_base 其他（N等） -> 尽量不动对侧（保持 other_orig），否则 N
    """
    guide_base = guide_base if guide_base in "AUGC" else "N"
    other_orig = other_orig if other_orig in "AUGCN" else "N"
    if guide_base in WC_COMP:
        return WC_COMP[guide_base]
    return other_orig if other_orig != "" else "N"


# =========================
# Pick mature/star from mature_seqs
# =========================
def pick_nonstar_mature(mature_seqs: Dict[str, str], pri_seq: str) -> Optional[Tuple[str, str]]:
    pri_seq = norm_rna(pri_seq)
    cands = []
    for k, v in (mature_seqs or {}).items():
        k = str(k)
        if k.endswith("*"):
            continue
        seq = norm_rna(v)
        if not seq:
            continue
        if seq in pri_seq:
            cands.append((k, seq))
    if not cands:
        return None
    cands_u21 = [x for x in cands if len(x[1]) == 21 and x[1].startswith("U")]
    return cands_u21[0] if cands_u21 else cands[0]


def pick_star_mature(mature_seqs: Dict[str, str], pri_seq: str) -> Optional[Tuple[str, str]]:
    pri_seq = norm_rna(pri_seq)
    cands = []
    for k, v in (mature_seqs or {}).items():
        k = str(k)
        if not k.endswith("*"):
            continue
        if k.lower().startswith("amirna"):
            continue
        seq = norm_rna(v)
        if not seq:
            continue
        if seq in pri_seq:
            cands.append((k, seq))
    if not cands:
        return None
    cands.sort(key=lambda x: (-len(x[1]), x[0]))
    return cands[0]


# =========================
# Step 1: replace guide + fix paired positions (pair_map fixed BEFORE replace)
# =========================
def replace_mature_and_fix_pairs_strict(
    pri_seq: str,
    pri_struct: str,
    old_mature: str,
    new_mature: str,
) -> Tuple[str, int, int]:
    pri_seq_n = norm_rna(pri_seq)
    pri_struct = (pri_struct or "").strip()
    if len(pri_seq_n) != len(pri_struct):
        raise ValueError(f"len mismatch: seq={len(pri_seq_n)} struct={len(pri_struct)}")

    old_mature = norm_rna(old_mature)
    new_mature = norm_rna(new_mature)
    if len(new_mature) != len(old_mature):
        raise ValueError(f"new_mature len != old_mature len: {len(new_mature)} vs {len(old_mature)}")

    pair_map = parse_dotbracket(pri_struct)

    s = choose_best_occurrence(pri_seq_n, pri_struct, old_mature)
    if s is None:
        raise ValueError("cannot locate old_mature in pri_seq")
    e = s + len(old_mature)

    seq_list = list(pri_seq_n)

    # (C) replace guide
    for k in range(len(new_mature)):
        seq_list[s + k] = new_mature[k]

    # (D) fix paired opposite bases ONLY when structure[i] is '(' or ')'
    for i in range(s, e):
        ch = pri_struct[i]
        if ch == ".":
            continue
        j = pair_map[i]
        if j == -1:
            continue
        guide_b = seq_list[i]
        other_orig = seq_list[j]
        seq_list[j] = strict_complement_for(guide_b, other_orig)

    return "".join(seq_list), s, e


def run_ami_added(
    data: Dict[str, Any],
    ami_seq: str,
) -> Dict[str, Any]:
    ami = norm_rna(ami_seq)
    if len(ami) != 21:
        raise ValueError(f"AMI must be 21nt, got len={len(ami)}")

    out: Dict[str, Any] = {}
    for entry_id, rec in data.items():
        if not isinstance(rec, dict):
            out[entry_id] = rec
            continue

        rec_new = dict(rec)
        pri_seq = rec.get("pri_seq") or ""
        pri_struct = rec.get("pri_structure") or ""
        mature_seqs = rec.get("mature_seqs") or {}

        if (not pri_seq) or (not pri_struct) or (not isinstance(mature_seqs, dict)):
            out[entry_id] = rec_new
            rec_new.setdefault("ami_edit", {})
            rec_new["ami_edit"]["status"] = "skip_missing_fields"
            continue

        pri_seq_n = norm_rna(pri_seq)
        pri_struct_s = pri_struct.strip()
        if len(pri_seq_n) != len(pri_struct_s):
            out[entry_id] = rec_new
            rec_new.setdefault("ami_edit", {})
            rec_new["ami_edit"]["status"] = "skip_len_mismatch"
            continue

        nonstar = pick_nonstar_mature(mature_seqs, pri_seq_n)
        if nonstar is None:
            out[entry_id] = rec_new
            rec_new.setdefault("ami_edit", {})
            rec_new["ami_edit"]["status"] = "skip_no_nonstar"
            continue
        nonstar_key, old_mature = nonstar

        star = pick_star_mature(mature_seqs, pri_seq_n)
        star_start = None
        star_len = None
        used_star_key = None
        if star is not None:
            star_key, old_star = star
            star_start = choose_best_occurrence(pri_seq_n, pri_struct_s, old_star)
            if star_start is not None:
                star_len = len(norm_rna(old_star))

        try:
            new_pri_seq, s, e = replace_mature_and_fix_pairs_strict(
                pri_seq=pri_seq_n,
                pri_struct=pri_struct_s,
                old_mature=old_mature,
                new_mature=ami,
            )
        except Exception as ex:
            out[entry_id] = rec_new
            rec_new.setdefault("ami_edit", {})
            rec_new["ami_edit"]["status"] = f"fail_replace: {ex}"
            continue

        rec_new["new_pri_seq"] = new_pri_seq

        mature_new = dict(mature_seqs)
        used_ami_key = safe_add_key(mature_new, "amirna", ami)

        if star_start is not None and star_len is not None:
            ami_star_seq = new_pri_seq[star_start : star_start + star_len]
            used_star_key = safe_add_key(mature_new, "amirna*", ami_star_seq)

        rec_new["mature_seqs"] = mature_new

        edit = rec_new.get("ami_edit")
        if not isinstance(edit, dict):
            edit = {}
        edit.update({
            "status": "ok",
            "ami_seq": ami,
            "added_key": used_ami_key,
            "added_star_key": used_star_key,
            "guide_located_from": nonstar_key,
            "old_guide_seq": old_mature,
            "guide_range_pri": [int(s), int(e)],
            "pairing_rule": "precompute pair_map from pri_structure; for i in guide_range with pri_structure[i] in '()': set paired base to Watson-Crick complement only (A-U, G-C).",
        })
        rec_new["ami_edit"] = edit

        out[entry_id] = rec_new

    return out


# =========================
# RNAfold runner (robust MFE parse)
# =========================
def _check_rnafold_available() -> None:
    subprocess.run(["RNAfold", "--version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)

def _parse_mfe_from_struct_line(struct_line: str) -> float:
    l = struct_line.rfind("(")
    r = struct_line.rfind(")")
    if l == -1 or r == -1 or r <= l:
        raise ValueError(f"no parentheses MFE block in: {struct_line}")
    inside = struct_line[l + 1 : r].strip()
    token = inside.split()[0]
    return float(token)

def run_rnafold_fasta(items: List[Tuple[str, str]]) -> Dict[str, Tuple[str, float]]:
    if not items:
        return {}

    buf = []
    for _id, seq in items:
        buf.append(f">{_id}")
        buf.append(seq)
    fasta = "\n".join(buf) + "\n"

    proc = subprocess.Popen(
        ["RNAfold", "--noPS"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out, err = proc.communicate(fasta)
    if proc.returncode != 0:
        raise RuntimeError(f"RNAfold failed (code={proc.returncode}). stderr:\n{err}")

    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    res: Dict[str, Tuple[str, float]] = {}
    i = 0
    while i < len(lines):
        if not lines[i].startswith(">"):
            i += 1
            continue
        _id = lines[i][1:].strip()
        if i + 2 >= len(lines):
            break
        _seq_out = lines[i + 1].strip().replace(" ", "")
        struct_line = lines[i + 2].strip()
        struct = struct_line.split()[0].strip()
        mfe = _parse_mfe_from_struct_line(struct_line)
        res[_id] = (struct, mfe)
        i += 3
    return res


# =========================
# Star range for bubble enumeration
# =========================
def get_star_range_from_mature_seqs(rec: Dict[str, Any]) -> Optional[Tuple[int, int, str, str]]:
    mature = rec.get("mature_seqs")
    if not isinstance(mature, dict):
        return None

    pri_seq = rec.get("pri_seq") or ""
    pri_struct = (rec.get("pri_structure") or "").strip()
    pri_seq_n = norm_rna(pri_seq)
    if not pri_seq_n or not pri_struct or len(pri_seq_n) != len(pri_struct):
        return None

    cands: List[Tuple[str, str]] = []
    for k, v in mature.items():
        ks = str(k)
        if not ks.endswith("*"):
            continue
        if ks.lower().startswith("amirna"):
            continue
        seq = norm_rna(str(v))
        if not seq:
            continue
        if seq in pri_seq_n:
            cands.append((ks, seq))
    if not cands:
        return None

    best = None
    best_score = (-1, -10**9)
    best_key = None
    best_len = None
    pair_map = parse_dotbracket(pri_struct)

    for ks, seq in cands:
        occs = find_all_occurrences(pri_seq_n, seq)
        for s in occs:
            L = len(seq)
            paired = 0
            for i in range(s, s + L):
                if 0 <= i < len(pair_map) and pair_map[i] != -1:
                    paired += 1
            score = (paired, -s)
            if score > best_score:
                best_score = score
                best = s
                best_key = ks
                best_len = L

    if best is None:
        return None
    return best, best + best_len, best_key, "star_from_mature_seqs"


def get_star_range_fallback_from_pairmap(rec: Dict[str, Any]) -> Optional[Tuple[int, int, str, str]]:
    pri_struct = (rec.get("pri_structure") or "").strip()
    new_pri_seq = rec.get("new_pri_seq") or ""
    if not pri_struct or not new_pri_seq:
        return None
    new_pri_seq = norm_rna(new_pri_seq)
    if len(new_pri_seq) != len(pri_struct):
        return None

    edit = rec.get("ami_edit")
    if not isinstance(edit, dict):
        return None
    gr = edit.get("guide_range_pri")
    if not (isinstance(gr, list) and len(gr) == 2):
        return None
    try:
        s = int(gr[0]); e = int(gr[1])
    except Exception:
        return None
    if s < 0 or e <= s or e > len(pri_struct):
        return None

    pair_map = parse_dotbracket(pri_struct)
    js = [pair_map[i] for i in range(s, e) if pair_map[i] != -1]
    if not js:
        return None
    a = min(js); b = max(js) + 1
    return a, b, "PAIRMAP_RANGE", "star_from_pairmap_fallback"


def get_star_range(rec: Dict[str, Any]) -> Optional[Tuple[int, int, str, str]]:
    x = get_star_range_from_mature_seqs(rec)
    if x is not None:
        return x
    return get_star_range_fallback_from_pairmap(rec)


def hamming_on_positions(seq_a: str, seq_b: str, positions: List[int]) -> int:
    d = 0
    for p in positions:
        if seq_a[p] != seq_b[p]:
            d += 1
    return d


# =========================
# Step 2: bubblefold (k==0 still RNAfold and require struct match)
# =========================
def bubblefold_one_record(
    entry_id: str,
    rec: Dict[str, Any],
    *,
    max_k: int,
    rnafold_batch: int,
    rank_mode: str,
) -> Tuple[Dict[str, Any], str]:
    rec_new = dict(rec)

    pri_struct = (rec.get("pri_structure") or "").strip()
    new_pri_seq = rec.get("new_pri_seq") or ""
    pri_mfe_val = rec.get("pri_mfe", None)

    if not pri_struct or not new_pri_seq:
        rec_new["bubble_status"] = "skip_missing_fields"
        return rec_new, "skip_missing_fields"

    new_pri_seq = norm_rna(new_pri_seq)
    if len(new_pri_seq) != len(pri_struct):
        rec_new["bubble_status"] = "skip_len_mismatch"
        rec_new.setdefault("bubble_edit", {})
        rec_new["bubble_edit"].update({
            "reason": "len(new_pri_seq) != len(pri_structure)",
            "len_new_pri_seq": len(new_pri_seq),
            "len_pri_structure": len(pri_struct),
        })
        return rec_new, "skip_len_mismatch"

    # star range (if unresolved, bubble_pos becomes empty, k==0 path still works)
    star_s = star_e = 0
    star_key = "NA"
    star_method = "unresolved"
    star_info = get_star_range(rec_new)
    if star_info is not None:
        star_s, star_e, star_key, star_method = star_info
        star_s = max(0, min(star_s, len(pri_struct)))
        star_e = max(0, min(star_e, len(pri_struct)))
        if star_e < star_s:
            star_s, star_e = 0, 0

    bubble_pos = [i for i in range(star_s, star_e) if pri_struct[i] == "."]
    k = len(bubble_pos)

    rec_new.setdefault("bubble_edit", {})
    rec_new["bubble_edit"].update({
        "star_range_pri": [int(star_s), int(star_e)],
        "star_key_used": star_key,
        "star_range_method": star_method,
        "bubble_positions": [int(x) for x in bubble_pos],
        "k": int(k),
        "max_k": int(max_k),
        "rnafold_batch": int(rnafold_batch),
        "rank_mode": rank_mode,
    })

    if k > max_k:
        rec_new["bubble_status"] = "skip_too_many_bubbles"
        rec_new["bubble_edit"]["reason"] = f"k={k} > max_k={max_k}"
        return rec_new, "skip_too_many_bubbles"

    # target mfe
    target_mfe = 0.0
    target_mfe_source = "fallback_0"
    try:
        if pri_mfe_val is not None:
            target_mfe = float(pri_mfe_val)
            target_mfe_source = "pri_mfe"
    except Exception:
        pass

    rec_new["bubble_edit"].update({
        "target_mfe": float(target_mfe),
        "target_mfe_source": target_mfe_source,
    })

    base_list = list(new_pri_seq)
    base_ref = new_pri_seq
    alphabet = ("A", "U", "G", "C")

    total_candidates = 4 ** k  # k==0 => 1
    tested = 0
    matched = 0
    best = None  # (key, idx, bases, struct, mfe, seq)

    def apply_bases(bases: Tuple[str, ...]) -> str:
        s = base_list[:]
        for p, b in zip(bubble_pos, bases):
            s[p] = b
        return "".join(s)

    def try_update(idx0: int, bases0: Tuple[str, ...], struct0: str, mfe0: float, seq0: str):
        nonlocal best, matched
        if struct0 != pri_struct:
            return
        matched += 1
        delta = abs(float(mfe0) - float(target_mfe))
        ham = hamming_on_positions(base_ref, seq0, bubble_pos)
        key = (ham, delta, idx0) if rank_mode == "hamming_then_delta" else (delta, ham, idx0)
        if best is None or key < best[0]:
            best = (key, idx0, bases0, struct0, float(mfe0), seq0)

    cand_iter = itertools.product(alphabet, repeat=k)  # k==0 => one empty tuple
    batch_items: List[Tuple[str, str]] = []
    batch_meta: List[Tuple[int, Tuple[str, ...]]] = []

    idx = 0
    for bases in cand_iter:
        seq = apply_bases(bases)
        cid = f"{entry_id}|cand{idx:07d}"
        batch_items.append((cid, seq))
        batch_meta.append((idx, bases))
        idx += 1

        if len(batch_items) >= rnafold_batch:
            tested += len(batch_items)
            try:
                out = run_rnafold_fasta(batch_items)
            except Exception as ex:
                rec_new["bubble_status"] = "skip_rnafold_failed"
                rec_new["bubble_edit"]["reason"] = f"RNAfold batch failed: {ex}"
                return rec_new, "skip_rnafold_failed"

            for (cid_in, seq_in), (idx0, bases0) in zip(batch_items, batch_meta):
                if cid_in not in out:
                    continue
                struct, mfe = out[cid_in]
                try_update(idx0, bases0, struct, mfe, seq_in)

            batch_items.clear()
            batch_meta.clear()

    if batch_items:
        tested += len(batch_items)
        try:
            out = run_rnafold_fasta(batch_items)
        except Exception as ex:
            rec_new["bubble_status"] = "skip_rnafold_failed"
            rec_new["bubble_edit"]["reason"] = f"RNAfold last batch failed: {ex}"
            return rec_new, "skip_rnafold_failed"

        for (cid_in, seq_in), (idx0, bases0) in zip(batch_items, batch_meta):
            if cid_in not in out:
                continue
            struct, mfe = out[cid_in]
            try_update(idx0, bases0, struct, mfe, seq_in)

    rec_new["bubble_edit"].update({
        "candidates_total": int(total_candidates),
        "candidates_tested": int(tested),
        "candidates_struct_matched": int(matched),
    })

    if best is None:
        rec_new["bubble_status"] = "no_struct_match"
        return rec_new, "no_struct_match"

    _, best_idx, best_bases, best_struct, best_mfe, best_seq = best
    best_delta = abs(best_mfe - float(target_mfe))
    best_ham = hamming_on_positions(base_ref, best_seq, bubble_pos)

    rec_new["bubble_status"] = "ok"
    rec_new["new_pri_seq_bubble"] = best_seq
    rec_new["bubble_edit"].update({
        "best_candidate_idx": int(best_idx),
        "best_bases_on_bubbles": "".join(best_bases),
        "best_struct": best_struct,
        "best_mfe": float(best_mfe),
        "best_abs_delta_mfe": float(best_delta),
        "best_hamming_on_bubbles": int(best_ham),
        "star_seq_after_bubble": (best_seq[star_s:star_e] if star_e > star_s else None),
    })
    return rec_new, "ok"


def run_bubblefold_dataset(
    data: Dict[str, Any],
    *,
    max_k: int,
    rnafold_batch: int,
    rank_mode: str,
    logger: logging.Logger,
    log_every: int,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    out: Dict[str, Any] = {}
    stats = Counter()

    items = list(data.items())
    n = len(items)

    for i, (entry_id, rec) in enumerate(items, start=1):
        if not isinstance(rec, dict):
            out[entry_id] = rec
            stats["skip_non_dict"] += 1
        else:
            new_rec, status = bubblefold_one_record(
                entry_id,
                rec,
                max_k=max_k,
                rnafold_batch=rnafold_batch,
                rank_mode=rank_mode,
            )
            out[entry_id] = new_rec
            stats[status] += 1

        if log_every > 0 and (i % log_every == 0 or i == n):
            logger.info(
                f"[bubblefold] {i}/{n} "
                + " ".join([f"{k}={stats[k]}" for k in ("ok","no_struct_match","skip_too_many_bubbles","skip_len_mismatch","skip_rnafold_failed","skip_missing_fields") if stats[k]])
            )

    return out, dict(stats)


# =========================
# AMI list loader
# =========================
def load_ami_list(ami_file: str) -> List[Tuple[str, str]]:
    lines = Path(ami_file).read_text(encoding="utf-8").splitlines()
    out = []
    idx = 1
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) == 1:
            name = f"ami{idx}"
            seq = parts[0]
        else:
            name = parts[0]
            seq = parts[1]
        seq = norm_rna(seq)
        if len(seq) != 21:
            raise ValueError(f"AMI {name} length != 21: len={len(seq)} seq={seq}")
        out.append((name, seq))
        idx += 1
    if not out:
        raise ValueError("No AMI sequences loaded from ami_file.")
    return out


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser("Batch ami replacement + bubblefold (RNAfold strict structure match)")
    ap.add_argument("--in_json", required=True, help="original pri JSON (before ami)")
    ap.add_argument("--ami_file", required=True, help="file with 7 lines of ami seqs (optional name + seq)")
    ap.add_argument("--out_dir", default="batch_out", help="output directory")
    ap.add_argument("--max_k", type=int, default=8, help="skip if bubble count k > max_k")
    ap.add_argument("--rnafold_batch", type=int, default=256, help="RNAfold fasta batch size")
    ap.add_argument("--rank_mode", choices=["delta_then_hamming", "hamming_then_delta"], default="delta_then_hamming")
    ap.add_argument("--log_file", default="", help="log path (default: out_dir/run.log)")
    ap.add_argument("--log_every", type=int, default=50, help="log progress every N entries")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_file = args.log_file or str(out_dir / "run.log")
    logger = setup_logger(log_file)

    logger.info("=== START ===")
    logger.info(f"in_json={args.in_json}")
    logger.info(f"ami_file={args.ami_file}")
    logger.info(f"out_dir={out_dir}")
    logger.info(f"max_k={args.max_k} rnafold_batch={args.rnafold_batch} rank_mode={args.rank_mode}")

    # check RNAfold
    try:
        _check_rnafold_available()
    except Exception as ex:
        logger.error(f"RNAfold not available: {ex}")
        raise

    base_data = json.loads(Path(args.in_json).read_text(encoding="utf-8"))
    if not isinstance(base_data, dict):
        raise ValueError("Top-level JSON must be dict/object")

    ami_list = load_ami_list(args.ami_file)
    logger.info(f"Loaded {len(ami_list)} ami sequences: " + ", ".join([n for n,_ in ami_list]))

    for ami_name, ami_seq in ami_list:
        t0 = time.time()
        logger.info(f"--- AMI RUN: {ami_name}  seq={ami_seq} ---")

        ami_added_path = out_dir / f"{Path(args.in_json).stem}.ami_added.{ami_name}.json"
        bubble_path    = out_dir / f"{Path(args.in_json).stem}.ami_added.bubblefold.{ami_name}.json"

        # Step 1
        logger.info("[step1] replace guide + strict pair fix (no wobble)")
        ami_added = run_ami_added(base_data, ami_seq)
        ami_added_path.write_text(json.dumps(ami_added, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        logger.info(f"[step1] wrote: {ami_added_path}")

        # Step 2
        logger.info("[step2] bubblefold exhaustive search + RNAfold strict structure match")
        bubble_out, stats = run_bubblefold_dataset(
            ami_added,
            max_k=args.max_k,
            rnafold_batch=args.rnafold_batch,
            rank_mode=args.rank_mode,
            logger=logger,
            log_every=args.log_every,
        )
        bubble_path.write_text(json.dumps(bubble_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        logger.info(f"[step2] wrote: {bubble_path}")
        logger.info("[step2] stats: " + " ".join([f"{k}={stats[k]}" for k in sorted(stats.keys())]))

        dt = time.time() - t0
        logger.info(f"--- AMI DONE: {ami_name}  elapsed={dt/60:.2f} min ---")

    logger.info("=== ALL DONE ===")


if __name__ == "__main__":
    main()
