#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bubble_simplified.py (for modeling_rinal_min.py)

提供两大功能（原 bubble.py 7个功能合并）：
A) run_inference_pipeline(...)
   - (可选) bubblefold 原始 JSON -> dual_ready JSON
   - 构造 Dataset + DataLoader
   - 用 modeling_rinal_min.load_model_checkpoint() 加载模型
   - 推理得到 start5/end5/start3/end3 的概率分布
   - 生成 pred / true / top1_prob / true_prob / score 等字段
   - 可选保存 inference_out

B) select_top_candidates(records, family_topn, global_topk)
   - 按 family 取 topN
   - 全局取 topK
   - 可选保存 selection_out

CLI 示例见文件底部 argparse。

依赖：
- modeling_rinal_min.py 需在同目录或 PYTHONPATH 可导入
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_CKPT = "checkpoints/best_model.pth"

import torch
from torch.utils.data import Dataset, DataLoader


# =============== 你原先的编码规则（保持一致） ===============
NUC_VOCAB = {"A": 1, "C": 2, "G": 3, "U": 4, "N": 5}   # 0 is PAD
STRUCT_VOCAB = {".": 1, "(": 2, ")": 3}               # 0 is PAD
PAD_ID = 0

SUPER_CLASS_ID_DEFAULT = {
    "Metazoa": 0,
    "Viridiplantae": 1,
    "Viruses": 2,
    "Alveolata": 3,
    "Chromalveolata": 3,
    "Mycetozoa": 3,
}

# =============== 导入你的最小模型定义（关键） ===============
# 你说你要“依靠这两个文件推理”，这里就是严格用 modeling_rinal_min 的加载方式。
from modeling_rinal_min import load_model_checkpoint  # noqa


# ----------------------------
# 基础工具
# ----------------------------
def _read_json(p: str) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _write_json(p: str, obj: Any) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _norm_seq(s: str) -> str:
    # 统一成 RNA (T->U)，并把非 ACGUN 的字符替成 N
    s = (s or "").strip().upper().replace("T", "U")
    return re.sub(r"[^ACGUN]", "N", s)


def _norm_struct(s: str) -> str:
    s = (s or "").strip()
    return "".join(ch for ch in s if ch in ".()")


def _encode_seq(seq: str) -> List[int]:
    return [NUC_VOCAB.get(c, 5) for c in seq]


def _encode_struct(st: str) -> List[int]:
    return [STRUCT_VOCAB.get(c, 1) for c in st]


def _overlap_len(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0) + 1)


def _decide_5p_3p_by_halves(
    length: int, span_a: Tuple[int, int], span_b: Tuple[int, int]
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """
    用 “左右半区” 来决定哪个 span 是 5p/3p（适合 hairpin 大多数情况）。
    span 采用闭区间 [s,e]
    """
    mid = length // 2
    left0, left1 = 0, max(0, mid - 1)
    right0, right1 = mid, length - 1

    s_a, e_a = span_a
    s_b, e_b = span_b

    a_left = _overlap_len(s_a, e_a, left0, left1)
    a_right = _overlap_len(s_a, e_a, right0, right1)
    b_left = _overlap_len(s_b, e_b, left0, left1)
    b_right = _overlap_len(s_b, e_b, right0, right1)

    a_side = "5p" if a_left >= a_right else "3p"
    b_side = "5p" if b_left >= b_right else "3p"

    if a_side != b_side:
        return (span_a, span_b) if a_side == "5p" else (span_b, span_a)
    # fallback：按起点更靠左的当 5p
    return (span_a, span_b) if s_a <= s_b else (span_b, span_a)


def _span_from_halfopen(rng: Any) -> Optional[Tuple[int, int]]:
    """
    输入类似 [start, endExclusive] -> 输出闭区间 (start, endInclusive)
    """
    if not (isinstance(rng, list) and len(rng) == 2):
        return None
    try:
        s = int(rng[0])
        e_excl = int(rng[1])
    except Exception:
        return None
    if e_excl <= s:
        return None
    return (s, e_excl - 1)


def _find_unique_span(seq: str, sub: str) -> Optional[Tuple[int, int]]:
    if not seq or not sub:
        return None
    s = seq.find(sub)
    if s < 0:
        return None
    return (s, s + len(sub) - 1)


# ----------------------------
# bubblefold -> dual_ready 转换（你现在的字段结构适配版）
# ----------------------------
def build_dual_ready_from_bubblefold(
    input_json_path: str,
    output_dual_ready_path: str,
    *,
    require_both_arms: bool = True,
    prefer_star_sources: Tuple[str, ...] = ("bubble_edit", "mature_seqs"),
) -> Dict[str, Any]:
    """
    将 bubblefold 原始 JSON 转成 dual_ready JSON（适配你现在的字段）：

    必需字段（每条记录）：
      - new_pri_seq
      - pri_structure
      - ami_edit.ami_seq
      - star: 优先 bubble_edit.star_seq_after_bubble / bubble_edit.star_seq / bubble_edit.amirna_star_seq
              否则 mature_seqs["amirna*"]（你说你有这个，就可以直接当 star）
      - guide_range_pri / star_range_pri 若存在就用；否则用子串定位

    输出 dual_ready 每条记录包含：
      uid, hp_ids, st_ids, start5,end5,start3,end3, has5,has3, super_id, length, family, header, species(可选)
    """
    data = _read_json(input_json_path)
    if not isinstance(data, dict):
        raise ValueError("input_json 顶层必须是 dict/object")

    out: Dict[str, Any] = {}
    stats = Counter()

    for entry_id, rec in data.items():
        stats["processed"] += 1
        if not isinstance(rec, dict):
            stats["skip_non_dict"] += 1
            continue

        pri = rec.get("new_pri_seq") or rec.get("pri_seq")  # 兜底
        if not pri:
            stats["skip_no_pri"] += 1
            continue
        pri = _norm_seq(pri)

        st = _norm_struct(rec.get("pri_structure") or rec.get("structure") or "")
        if not st:
            stats["skip_no_structure"] += 1
            continue

        if len(pri) != len(st):
            stats["skip_len_mismatch"] += 1
            continue

        ami_edit = rec.get("ami_edit") if isinstance(rec.get("ami_edit"), dict) else {}
        bubble_edit = rec.get("bubble_edit") if isinstance(rec.get("bubble_edit"), dict) else {}
        mature_seqs = rec.get("mature_seqs") if isinstance(rec.get("mature_seqs"), dict) else {}

        ami_seq = _norm_seq(ami_edit.get("ami_seq") or "")
        if not ami_seq:
            stats["skip_no_ami_seq"] += 1
            continue

        # star_seq：优先 bubble_edit，其次 mature_seqs["amirna*"]
        star_seq = ""
        if "bubble_edit" in prefer_star_sources:
            star_seq = (
                bubble_edit.get("star_seq_after_bubble")
                or bubble_edit.get("star_seq")
                or bubble_edit.get("amirna_star_seq")
                or ""
            )
        if (not star_seq) and ("mature_seqs" in prefer_star_sources):
            star_seq = mature_seqs.get("amirna*") or ""

        star_seq = _norm_seq(star_seq)
        if not star_seq:
            stats["skip_no_star_seq"] += 1
            continue

        # span
        span_a = _span_from_halfopen(ami_edit.get("guide_range_pri"))
        span_b = _span_from_halfopen(bubble_edit.get("star_range_pri"))

        # 若没范围：用子串定位（要求能找到）
        if span_a is None:
            span_a = _find_unique_span(pri, ami_seq)
        if span_b is None:
            span_b = _find_unique_span(pri, star_seq)

        if span_a is None:
            stats["skip_no_ami_span"] += 1
            continue
        if span_b is None:
            stats["skip_no_star_span"] += 1
            continue

        span5, span3 = _decide_5p_3p_by_halves(len(pri), span_a, span_b)
        s5, e5 = span5
        s3, e3 = span3

        if require_both_arms:
            ok = 0 <= s5 <= e5 < len(pri) and 0 <= s3 <= e3 < len(pri)
            if not ok:
                stats["skip_bad_spans"] += 1
                continue

        cls_name = (rec.get("class") or "").strip() or "Viridiplantae"
        super_id = SUPER_CLASS_ID_DEFAULT.get(cls_name, 0)

        out[str(entry_id)] = {
            "uid": str(entry_id),
            "hp_ids": _encode_seq(pri),
            "st_ids": _encode_struct(st),
            "start5": int(s5),
            "end5": int(e5),
            "start3": int(s3),
            "end3": int(e3),
            "has5": True,
            "has3": True,
            "super_id": int(super_id),
            "length": int(len(pri)),
            "family": rec.get("family_key") or rec.get("family") or "UNK",
            "species": rec.get("species"),
            "header": rec.get("header"),
        }
        stats["ok"] += 1

    _write_json(output_dual_ready_path, out)
    return {"input_json": input_json_path, "output_dual_ready": output_dual_ready_path, "stats": dict(stats), "total": len(data)}


# ----------------------------
# Dataset / Collate（为 modeling_rinal_min 模型准备 hp_ids/st_ids/attn_mask/super_id）
# ----------------------------
@dataclass
class DualReadyItem:
    uid: str
    hp_ids: List[int]
    st_ids: List[int]
    start5: int
    end5: int
    start3: int
    end3: int
    has5: bool
    has3: bool
    super_id: int
    family: str
    species: Optional[str]
    header: Optional[str]


class DualReadyDataset(Dataset):
    def __init__(self, dual_ready_json_path: str):
        obj = _read_json(dual_ready_json_path)
        if not isinstance(obj, dict):
            raise ValueError("dual_ready_json 顶层必须是 dict")

        self.items: List[DualReadyItem] = []
        for uid, rec in obj.items():
            if not isinstance(rec, dict):
                continue
            hp = rec.get("hp_ids")
            st = rec.get("st_ids")
            if not (isinstance(hp, list) and isinstance(st, list) and len(hp) > 0 and len(st) > 0):
                continue
            if len(hp) != len(st):
                continue

            self.items.append(
                DualReadyItem(
                    uid=str(rec.get("uid", uid)),
                    hp_ids=[int(x) for x in hp],
                    st_ids=[int(x) for x in st],
                    start5=int(rec.get("start5", 0)),
                    end5=int(rec.get("end5", 0)),
                    start3=int(rec.get("start3", 0)),
                    end3=int(rec.get("end3", 0)),
                    has5=bool(rec.get("has5", True)),
                    has3=bool(rec.get("has3", True)),
                    super_id=int(rec.get("super_id", 0)),
                    family=str(rec.get("family", "UNK")),
                    species=rec.get("species"),
                    header=rec.get("header"),
                )
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        it = self.items[idx]
        return {
            "uid": it.uid,
            "hp_ids": torch.tensor(it.hp_ids, dtype=torch.long),
            "st_ids": torch.tensor(it.st_ids, dtype=torch.long),
            "start5": torch.tensor(it.start5, dtype=torch.long),
            "end5": torch.tensor(it.end5, dtype=torch.long),
            "start3": torch.tensor(it.start3, dtype=torch.long),
            "end3": torch.tensor(it.end3, dtype=torch.long),
            "has5": torch.tensor(it.has5, dtype=torch.bool),
            "has3": torch.tensor(it.has3, dtype=torch.bool),
            "super_id": torch.tensor(it.super_id, dtype=torch.long),
            "family": it.family,
            "species": it.species,
            "header": it.header,
        }


def collate_dual_ready(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    max_len = max(int(x["hp_ids"].shape[0]) for x in batch)

    def _pad_1d(x: torch.Tensor, tgt: int) -> torch.Tensor:
        out = x.new_full((tgt,), PAD_ID)
        out[: x.shape[0]] = x
        return out

    hp_ids = torch.stack([_pad_1d(x["hp_ids"], max_len) for x in batch], dim=0)  # [B,T]
    st_ids = torch.stack([_pad_1d(x["st_ids"], max_len) for x in batch], dim=0)  # [B,T]
    attn_mask = torch.stack(
        [
            torch.cat(
                [
                    torch.ones(int(x["hp_ids"].shape[0]), dtype=torch.bool),
                    torch.zeros(max_len - int(x["hp_ids"].shape[0]), dtype=torch.bool),
                ],
                dim=0,
            )
            for x in batch
        ],
        dim=0,
    )  # [B,T] True=valid

    return {
        "hp_ids": hp_ids,
        "st_ids": st_ids,
        "attn_mask": attn_mask,
        "super_id": torch.stack([x["super_id"] for x in batch], dim=0),
        "true": {
            "s5": torch.stack([x["start5"] for x in batch], dim=0),
            "e5": torch.stack([x["end5"] for x in batch], dim=0),
            "s3": torch.stack([x["start3"] for x in batch], dim=0),
            "e3": torch.stack([x["end3"] for x in batch], dim=0),
            "has5": torch.stack([x["has5"] for x in batch], dim=0),
            "has3": torch.stack([x["has3"] for x in batch], dim=0),
        },
        "meta": {
            "uid": [x["uid"] for x in batch],
            "family": [x.get("family") for x in batch],
            "species": [x.get("species") for x in batch],
            "header": [x.get("header") for x in batch],
        },
    }


# ----------------------------
# 推理：严格按 modeling_rinal_min 输出 key 来做
# ----------------------------
@torch.no_grad()
def _infer_batches(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str,
    use_amp: bool,
) -> List[Dict[str, Any]]:
    model.eval()
    dev = torch.device(device)

    out_rows: List[Dict[str, Any]] = []

    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if (use_amp and dev.type == "cuda") else nullcontext()

    # local nullcontext for cpu / disabled amp
    # (避免额外依赖 contextlib 在顶层)
    # noqa: F821
    for batch in loader:
        hp_ids = batch["hp_ids"].to(dev, non_blocking=True)
        st_ids = batch["st_ids"].to(dev, non_blocking=True)
        attn_mask = batch["attn_mask"].to(dev, non_blocking=True)
        super_id = batch["super_id"].to(dev, non_blocking=True)

        true = batch["true"]
        s5_t = true["s5"].to(dev)
        e5_t = true["e5"].to(dev)
        s3_t = true["s3"].to(dev)
        e3_t = true["e3"].to(dev)
        has5 = true["has5"].to(dev)
        has3 = true["has3"].to(dev)

        meta = batch["meta"]
        uids = meta["uid"]
        fams = meta["family"]
        species = meta["species"]
        headers = meta["header"]

        B, T = hp_ids.shape

        with amp_ctx:
            logits = model(hp_ids=hp_ids, st_ids=st_ids, attn_mask=attn_mask, super_id=super_id)

        # === modeling_rinal_min: out keys are "start5","end5","start3","end3" (each [B,T]) ===
        for k in ("start5", "end5", "start3", "end3"):
            if k not in logits:
                raise KeyError(f"Model output missing key={k}. Got keys={list(logits.keys())}")

        # mask padding positions to -inf before softmax（否则 padding 会影响 argmax）
        pad_mask = (~attn_mask).bool()  # True=PAD
        def _masked_softmax(x: torch.Tensor) -> torch.Tensor:
            x = x.masked_fill(pad_mask, float("-inf"))
            return torch.softmax(x, dim=-1)

        p_s5 = _masked_softmax(logits["start5"].float())
        p_e5 = _masked_softmax(logits["end5"].float())
        p_s3 = _masked_softmax(logits["start3"].float())
        p_e3 = _masked_softmax(logits["end3"].float())

        # top1
        s5_pred = torch.argmax(p_s5, dim=-1)
        e5_pred = torch.argmax(p_e5, dim=-1)
        s3_pred = torch.argmax(p_s3, dim=-1)
        e3_pred = torch.argmax(p_e3, dim=-1)

        # top1 probs
        s5_top1 = p_s5.gather(1, s5_pred.unsqueeze(1)).squeeze(1)
        e5_top1 = p_e5.gather(1, e5_pred.unsqueeze(1)).squeeze(1)
        s3_top1 = p_s3.gather(1, s3_pred.unsqueeze(1)).squeeze(1)
        e3_top1 = p_e3.gather(1, e3_pred.unsqueeze(1)).squeeze(1)

        # true probs（注意：true index 可能 > T-1 的话要保护）
        def _safe_gather(prob: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            idx2 = idx.clamp(min=0, max=T - 1)
            return prob.gather(1, idx2.unsqueeze(1)).squeeze(1)

        s5_true_p = _safe_gather(p_s5, s5_t)
        e5_true_p = _safe_gather(p_e5, e5_t)
        s3_true_p = _safe_gather(p_s3, s3_t)
        e3_true_p = _safe_gather(p_e3, e3_t)

        # 组装记录（回 CPU）
        for i in range(B):
            row = {
                "uid": str(uids[i]),
                "family": fams[i] if fams[i] is not None else "UNK",
                "species": species[i],
                "header": headers[i],
                "pred": {
                    "s5": int(s5_pred[i].item()),
                    "e5": int(e5_pred[i].item()),
                    "s3": int(s3_pred[i].item()),
                    "e3": int(e3_pred[i].item()),
                },
                "true": {
                    "s5": int(s5_t[i].item()),
                    "e5": int(e5_t[i].item()),
                    "s3": int(s3_t[i].item()),
                    "e3": int(e3_t[i].item()),
                    "has5": bool(has5[i].item()),
                    "has3": bool(has3[i].item()),
                },
                "top1_prob": {
                    "s5": float(s5_top1[i].item()),
                    "e5": float(e5_top1[i].item()),
                    "s3": float(s3_top1[i].item()),
                    "e3": float(e3_top1[i].item()),
                },
                "true_prob": {
                    "s5": float(s5_true_p[i].item()),
                    "e5": float(e5_true_p[i].item()),
                    "s3": float(s3_true_p[i].item()),
                    "e3": float(e3_true_p[i].item()),
                },
            }
            out_rows.append(row)

    return out_rows


# ----------------------------
# 计算 guide_arm & score（你之前的规则：score = true_prob(start)*true_prob(end) on guide arm）
# ----------------------------
def _infer_guide_arm_from_meta(meta: Dict[str, Any], true_spans: Dict[str, Any]) -> Optional[str]:
    """
    你要求必须用 ami_edit.ami_seq 单一指定 guide。
    因此：用 true 的 (s5,e5)/(s3,e3) 去切 meta['new_pri_seq']，看哪段等于 ami_seq。
    """
    ami_edit = meta.get("ami_edit") if isinstance(meta.get("ami_edit"), dict) else {}
    ami_seq = ami_edit.get("ami_seq")
    if not isinstance(ami_seq, str) or not ami_seq.strip():
        return None
    ami_seq = _norm_seq(ami_seq)

    pri = meta.get("new_pri_seq") or meta.get("pri_seq")
    if not isinstance(pri, str) or not pri.strip():
        return None
    pri = _norm_seq(pri)

    s5, e5 = int(true_spans["s5"]), int(true_spans["e5"])
    s3, e3 = int(true_spans["s3"]), int(true_spans["e3"])

    def _slice(s: int, e: int) -> Optional[str]:
        if s < 0 or e < s or e >= len(pri):
            return None
        return pri[s : e + 1]

    seq5 = _slice(s5, e5)
    seq3 = _slice(s3, e3)
    if seq5 == ami_seq:
        return "5p"
    if seq3 == ami_seq:
        return "3p"
    return None


def _compute_score(row: Dict[str, Any], guide_arm: Optional[str]) -> Optional[float]:
    if guide_arm not in ("5p", "3p"):
        return None
    tp = row.get("true_prob", {})
    if guide_arm == "5p":
        a, b = tp.get("s5"), tp.get("e5")
    else:
        a, b = tp.get("s3"), tp.get("e3")
    if a is None or b is None:
        return None
    return float(a) * float(b)


def _load_meta_map(meta_json_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if not meta_json_path:
        return {}
    obj = _read_json(meta_json_path)
    if not isinstance(obj, dict):
        return {}
    return {str(k): v for k, v in obj.items() if isinstance(v, dict)}


# ----------------------------
# 高层接口 A：推理管线
# ----------------------------
def run_inference_pipeline(
    *,
    ckpt_path: str,
    device: str = "cuda",
    batch_size: int = 64,
    num_workers: int = 2,
    use_amp: bool = True,
    dual_ready_json_path: Optional[str] = None,
    input_json_path: Optional[str] = None,
    generated_dual_ready_path: Optional[str] = None,
    require_both_arms: bool = True,
    bubble_meta_json_path: Optional[str] = None,
    subset_filter: Optional[Callable[[Dict[str, Any]], bool]] = None,
    output_json_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    dual_ready_json_path 与 input_json_path 至少提供一个：
      - 提供 dual_ready_json_path：直接推理
      - 提供 input_json_path：先转 dual_ready，再推理
    """
    if not dual_ready_json_path and not input_json_path:
        raise ValueError("dual_ready_json_path 和 input_json_path 至少要提供一个")

    effective_dual = dual_ready_json_path
    if effective_dual is None:
        if generated_dual_ready_path is None:
            generated_dual_ready_path = str(Path(input_json_path).with_suffix(".dual_ready.json"))
        build_dual_ready_from_bubblefold(
            input_json_path=input_json_path,
            output_dual_ready_path=generated_dual_ready_path,
            require_both_arms=require_both_arms,
        )
        effective_dual = generated_dual_ready_path

    # 1) model (from modeling_rinal_min)
    model = load_model_checkpoint(ckpt_path, device=device)

    # 2) data
    ds = DualReadyDataset(effective_dual)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.startswith("cuda")),
        collate_fn=collate_dual_ready,
    )

    # 3) inference
    rows = _infer_batches(model=model, loader=loader, device=device, use_amp=use_amp)

    # 4) enrich meta: family/name/guide_arm/score
    meta_json = bubble_meta_json_path or input_json_path
    meta_map = _load_meta_map(meta_json)

    enriched: List[Dict[str, Any]] = []
    for r in rows:
        uid = str(r["uid"])
        meta = meta_map.get(uid, {})

        # family 兜底（dual_ready 里已有，但 meta 可能更完整）
        r["family"] = meta.get("family_key") or meta.get("family") or r.get("family") or "UNK"

        # display_name：优先 meta.name/gid，否则 uid
        r["display_name"] = str(meta.get("name") or meta.get("gid") or uid)

        # guide_arm + score
        guide_arm = _infer_guide_arm_from_meta(meta, r["true"]) if meta else None
        r["guide_arm"] = guide_arm
        r["score"] = _compute_score(r, guide_arm)

        # 附带一点 meta 方便你排查
        r["meta"] = {
            "gid": meta.get("gid"),
            "species": meta.get("species", r.get("species")),
            "ami_seq": (meta.get("ami_edit") or {}).get("ami_seq") if isinstance(meta.get("ami_edit"), dict) else None,
            "amirna_star": (meta.get("mature_seqs") or {}).get("amirna*") if isinstance(meta.get("mature_seqs"), dict) else None,
        }

        if subset_filter is not None and not subset_filter(r):
            continue
        enriched.append(r)

    if output_json_path:
        _write_json(output_json_path, enriched)

    return enriched


# ----------------------------
# 高层接口 B：筛选
# ----------------------------
def select_top_candidates(
    records: List[Dict[str, Any]],
    *,
    family_topn: int = 3,
    global_topk: Optional[int] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    valid = [r for r in records if r.get("score") is not None]
    valid.sort(key=lambda x: (-float(x["score"]), str(x.get("uid", ""))))

    per_family: List[Dict[str, Any]] = []
    fam_cnt: Dict[str, int] = defaultdict(int)
    for r in valid:
        fam = str(r.get("family", "UNK"))
        if fam_cnt[fam] >= family_topn:
            continue
        fam_cnt[fam] += 1
        per_family.append(r)

    global_rows = valid if global_topk is None else valid[: max(int(global_topk), 0)]
    return {"per_family": per_family, "global_topk": global_rows}


# ----------------------------
# CLI
# ----------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="bubble simplified pipeline (modeling_rinal_min backend)")
    p.add_argument("--ckpt", type=str, default=DEFAULT_CKPT, help=f"model checkpoint path (default: {DEFAULT_CKPT})")

    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--input-json", type=str, default=None, help="原始 bubblefold json（未 dual_ready）")
    g.add_argument("--dual-ready-json", type=str, default=None, help="已经准备好的 dual_ready json")

    p.add_argument("--generated-dual-ready-json", type=str, default=None, help="自动转换 dual_ready 的输出路径（仅当 --input-json）")
    p.add_argument("--require-both-arms", action="store_true", help="转换 dual_ready 时要求 5p/3p 都有效（默认 False）")

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-amp", action="store_true")

    p.add_argument("--family-topn", type=int, default=3)
    p.add_argument("--global-topk", type=int, default=200)

    p.add_argument("--inference-out", type=str, default=None, help="保存推理结果（List[dict]）")
    p.add_argument("--selection-out", type=str, default=None, help="保存筛选结果（dict: per_family/global_topk）")

    return p


def _main_cli() -> None:
    args = _build_cli_parser().parse_args()

    if not Path(args.ckpt).is_file():
        raise FileNotFoundError(
            f"--ckpt not found: {args.ckpt}. "
            "Place best_model.pth under checkpoints/ or pass an explicit path."
        )

    results = run_inference_pipeline(
        ckpt_path=args.ckpt,
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        dual_ready_json_path=args.dual_ready_json,
        input_json_path=args.input_json,
        generated_dual_ready_path=args.generated_dual_ready_json,
        require_both_arms=bool(args.require_both_arms),
        bubble_meta_json_path=args.input_json,  # 用原始 json 当 meta（含 ami_edit 等）
        output_json_path=args.inference_out,
    )

    selected = select_top_candidates(
        results,
        family_topn=args.family_topn,
        global_topk=args.global_topk,
    )

    if args.selection_out:
        _write_json(args.selection_out, selected)

    print(
        json.dumps(
            {
                "inference_count": len(results),
                "per_family_count": len(selected["per_family"]),
                "global_topk_count": len(selected["global_topk"]),
            },
            ensure_ascii=False,
        )
    )


# ---- small helper ----
from contextlib import nullcontext  # placed late to keep top imports minimal


if __name__ == "__main__":
    _main_cli()

