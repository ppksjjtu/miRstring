#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Minimal model-definition module (inference-friendly) extracted from model_rinal_1_27.py

What is included:
- ERNIE-RNA featurizer wrapper
- Structure embedding + fusion
- (Optional) structure->backbone cross-attention
- Shared encoder (optional)
- Per-super-class tail encoders
- Per-super-class span heads (+ optional len/fb auxiliary heads)
- make_model_from_cfg() and load_model_checkpoint()

What is intentionally removed:
- Dataset/Collate
- Loss/metrics
- Training loop, optimizer, scheduler, early-stop, etc.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------
# External ERNIE-RNA deps
# --------------------------
# Your original code relies on these utilities.
# Keep the same import paths so you can reuse your existing environment.
try:
    from src.utils import ErnieRNAOnestage, load_pretrained_ernierna, prepare_input_for_ernierna
except Exception as e:
    raise ImportError(
        "Failed to import ERNIE-RNA helpers from `src.utils`.\n"
        "Make sure your repo keeps `src/` and ERNIE-RNA code layout unchanged, "
        "or update these imports to your actual paths.\n"
        f"Original error: {repr(e)}"
    )


# --------------------------
# Minimal CFG (MODEL ONLY)
# --------------------------
# If you want, you can overwrite this from your inference script.
CFG_MODEL: Dict[str, Any] = {
    "ernie_ckpt": "./checkpoint/ERNIE-RNA_checkpoint/ERNIE-RNA_pretrain.pt",
    "ernie_vocab_root": "./src/dict/",
    "ernie_layer_idx": 12,

    "fuse_mode": "concat",   # 'sum' or 'concat'
    "d_struct": 128,
    "d_model": 384,          # only used when fuse_mode='concat'
    "shared_layers": 3,
    "nhead": 8,
    "dim_ff": 1536,
    "dropout": 0.10,
    "norm_first": True,
    "num_super_classes": 4,

    "tail_cfg": {0: {"layers": 4}, 1: {"layers": 3}, 2: {"layers": 0}, 3: {"layers": 0}},
    "head_cfg": {
        0: {"hidden": 384, "dropout": 0.10},
        1: {"hidden": 384, "dropout": 0.10},
        2: {"hidden": 0,   "dropout": 0.10},
        3: {"hidden": 0,   "dropout": 0.10},
    },

    "finetune_backbone": False,

    "use_len_head": True,
    "use_fb_head": True,

    "use_cross_attn": True,
    "cross_dim_ff": 1024,
}


# --------------------------
# Vocab (same as original)
# --------------------------
NUC_VOCAB: Dict[str, int] = {"A": 1, "C": 2, "G": 3, "U": 4, "N": 5}  # 0 is PAD
STRUCT_VOCAB: Dict[str, int] = {".": 1, "(": 2, ")": 3}              # 0 is PAD
ID2NUC: Dict[int, str] = {v: k for k, v in NUC_VOCAB.items()}


# --------------------------
# Helpers
# --------------------------
def ids_to_seq_strings(hp_ids: torch.Tensor, attn_mask: torch.Tensor) -> List[str]:
    """
    hp_ids: [B,T] long, 0=PAD
    attn_mask: [B,T] bool, True=valid
    return: list[str], length B, unpadded RNA strings
    """
    hp_ids_cpu = hp_ids.detach().cpu()
    attn_cpu = attn_mask.detach().cpu()
    B, T = hp_ids_cpu.shape
    seqs: List[str] = []
    for b in range(B):
        L = int(attn_cpu[b].sum().item())
        s = "".join(ID2NUC.get(int(hp_ids_cpu[b, t].item()), "N") for t in range(L))
        seqs.append(s)
    return seqs


def pad_to_T(x_list: List[torch.Tensor], T: int) -> torch.Tensor:
    """
    x_list: B tensors of shape [Li, D]
    returns: [B, T, D] right-padded with zeros; if Li > T, it truncates to T
    """
    B = len(x_list)
    if B == 0:
        return torch.zeros((0, T, 0))
    D = int(x_list[0].shape[-1])
    out = x_list[0].new_zeros((B, T, D))
    for i, xi in enumerate(x_list):
        Li = int(xi.shape[0])
        L = min(Li, T)
        if L > 0:
            out[i, :L] = xi[:L]
    return out


def _masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    h: [B,T,D], mask: [B,T] bool
    return: [B,D]
    """
    m = mask.unsqueeze(-1).float()
    denom = m.sum(dim=1).clamp(min=1.0)
    return (h * m).sum(dim=1) / denom


# --------------------------
# ERNIE-RNA featurizer
# --------------------------
class ErnieRNAFeaturizer(nn.Module):
    """
    Produces token-level embeddings from ERNIE-RNA for each sequence.
    Output is padded/truncated to [B, T, 768], excluding [CLS]/[EOS].
    """
    def __init__(
        self,
        pretrained_model_path: str,
        vocab_root: str,
        device: str = "cuda",
        layer_idx: int = 12,
        finetune: bool = False,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.layer_idx = int(layer_idx)
        self.finetune = bool(finetune)

        model_pretrained = load_pretrained_ernierna(pretrained_model_path, {"data": vocab_root})
        self.encoder = ErnieRNAOnestage(model_pretrained.encoder).to(self.device)

        if not self.finetune:
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad = False

    def _seq_to_index(self, sequences: List[str]) -> Tuple[np.ndarray, List[int]]:
        rna_len_lst = [len(ss) for ss in sequences]
        if len(rna_len_lst) == 0:
            return np.zeros((0, 2)), []
        max_len = max(rna_len_lst)
        assert max_len <= 1022, f"ERNIE-RNA expects length <= 1022, got {max_len}"
        seq_nums = len(rna_len_lst)
        rna_index = np.ones((seq_nums, max_len + 2))
        for i in range(seq_nums):
            for j in range(rna_len_lst[i]):
                ch = sequences[i][j]
                if ch in set("Aa"):
                    rna_index[i][j + 1] = 5
                elif ch in set("Cc"):
                    rna_index[i][j + 1] = 7
                elif ch in set("Gg"):
                    rna_index[i][j + 1] = 4
                elif ch in set("TUtu"):
                    rna_index[i][j + 1] = 6
                else:
                    rna_index[i][j + 1] = 3
            rna_index[i][rna_len_lst[i] + 1] = 2  # eos
        rna_index[:, 0] = 0  # cls
        return rna_index, rna_len_lst

    def forward(self, seqs: List[str], T: int) -> torch.Tensor:
        if len(seqs) == 0:
            return torch.zeros((0, T, 768), device=self.device)

        rna_index, rna_len_lst = self._seq_to_index(seqs)
        outputs: List[torch.Tensor] = []

        ctx = nullcontext() if self.finetune else torch.no_grad()
        with ctx:
            for index, seq_len in zip(rna_index, rna_len_lst):
                one_d, two_d = prepare_input_for_ernierna(index, seq_len)
                one_d = one_d.to(self.device)
                two_d = two_d.to(self.device)

                out = self.encoder(one_d, two_d, layer_idx=self.layer_idx)
                token_feat = out[-1, 0] if out.dim() == 4 else out
                if token_feat.dim() == 3:
                    token_feat = token_feat[0]

                # keep only real tokens, drop [CLS]/[EOS]
                token_feat = token_feat[1: seq_len + 1]
                outputs.append(token_feat)

        return pad_to_T(outputs, T)


# --------------------------
# Structure embedding + fusion
# --------------------------
class StructEmbed(nn.Module):
    def __init__(self, struct_vocab_size: int = 1 + len(STRUCT_VOCAB), d_struct: int = 128, pad_id: int = 0):
        super().__init__()
        self.emb = nn.Embedding(struct_vocab_size, d_struct, padding_idx=pad_id)

    def forward(self, st_ids: torch.Tensor) -> torch.Tensor:
        return self.emb(st_ids)  # [B,T,Ds]


class FuseProject(nn.Module):
    """
    fuse_mode='sum': project struct Ds->Dr then add to backbone features
    fuse_mode='concat': concat [Dr+Ds] then project to d_model
    """
    def __init__(
        self,
        d_backbone: int,
        d_struct: int,
        d_model: Optional[int] = None,
        fuse_mode: str = "sum",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.fuse_mode = fuse_mode
        if fuse_mode == "sum":
            self.struct_proj = nn.Linear(d_struct, d_backbone, bias=False)
            self.out_dim = d_backbone
            self.post = nn.Identity()
        elif fuse_mode == "concat":
            if d_model is None:
                raise ValueError("fuse_mode='concat' requires d_model")
            self.in_proj = nn.Linear(d_backbone + d_struct, d_model)
            self.post = nn.Dropout(dropout)
            self.out_dim = d_model
        else:
            raise ValueError("fuse_mode must be 'sum' or 'concat'")

    def forward(self, r_feat: torch.Tensor, s_feat: torch.Tensor) -> torch.Tensor:
        if self.fuse_mode == "sum":
            return r_feat + self.struct_proj(s_feat)
        z = torch.cat([r_feat, s_feat], dim=-1)
        return self.post(self.in_proj(z))


# --------------------------
# Blocks
# --------------------------
class SinPos(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = int(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        pe = x.new_zeros(T, D)
        pos = torch.arange(0, T, device=x.device, dtype=x.dtype).unsqueeze(1)
        div = torch.exp(torch.arange(0, D, 2, device=x.device, dtype=x.dtype) * (-math.log(10000.0) / D))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return x + pe.unsqueeze(0)


class TailEncoder(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_ff: int, num_layers: int = 0,
                 dropout: float = 0.1, norm_first: bool = True):
        super().__init__()
        if num_layers <= 0:
            self.encoder = nn.Identity()
        else:
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_ff,
                dropout=dropout,
                batch_first=True,
                norm_first=norm_first,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, norm=nn.LayerNorm(d_model))

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if isinstance(self.encoder, nn.Identity):
            return x
        return self.encoder(x, src_key_padding_mask=key_padding_mask)


class CrossAttnBlock(nn.Module):
    """
    Cross-attention block:
    Q from backbone token features; K/V from projected structure embeddings.
    """
    def __init__(self, d_model: int, nhead: int, dim_ff: int = 1024,
                 dropout: float = 0.1, norm_first: bool = True):
        super().__init__()
        self.norm_first = bool(norm_first)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout_ff = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(
        self,
        q: torch.Tensor,                          # [B,T,D]
        kv: torch.Tensor,                         # [B,T,D]
        key_padding_mask: Optional[torch.Tensor] = None,  # [B,T] True=pad
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.norm_first:
            qn = self.norm1(q)
            attn_out, attn_w = self.attn(qn, kv, kv, key_padding_mask=key_padding_mask)
            q2 = q + self.dropout1(attn_out)

            q2n = self.norm2(q2)
            ff = self.linear2(self.dropout_ff(F.gelu(self.linear1(q2n))))
            out = q2 + self.dropout2(ff)
        else:
            attn_out, attn_w = self.attn(q, kv, kv, key_padding_mask=key_padding_mask)
            q2 = self.norm1(q + self.dropout1(attn_out))
            ff = self.linear2(self.dropout_ff(F.gelu(self.linear1(q2))))
            out = self.norm2(q2 + self.dropout2(ff))
        return out, attn_w


class SpanHead(nn.Module):
    def __init__(self, d_in: int, hidden: int = 384, dropout: float = 0.1):
        super().__init__()
        if hidden > 0:
            self.net = nn.Sequential(
                nn.Linear(d_in, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )
        else:
            self.net = nn.Linear(d_in, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)  # [B,T]


class MixedHeadBank(nn.Module):
    """
    Per-super-class head banks (4 span logits each).
    """
    def __init__(self, num_super_classes: int, d_in: int, head_cfg: Dict[int, Dict[str, Any]]):
        super().__init__()
        banks: List[nn.Module] = []
        for cid in range(int(num_super_classes)):
            cfg = head_cfg.get(cid, {"hidden": 0, "dropout": 0.1})
            bank = nn.ModuleDict({
                "start5": SpanHead(d_in, cfg.get("hidden", 0), cfg.get("dropout", 0.1)),
                "end5":   SpanHead(d_in, cfg.get("hidden", 0), cfg.get("dropout", 0.1)),
                "start3": SpanHead(d_in, cfg.get("hidden", 0), cfg.get("dropout", 0.1)),
                "end3":   SpanHead(d_in, cfg.get("hidden", 0), cfg.get("dropout", 0.1)),
            })
            banks.append(bank)
        self.banks = nn.ModuleList(banks)

    def forward(self, h: torch.Tensor, super_id: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T, _ = h.shape
        dtype = h.dtype
        out: Dict[str, torch.Tensor] = {
            "start5": h.new_full((B, T), 0.0),
            "end5":   h.new_full((B, T), 0.0),
            "start3": h.new_full((B, T), 0.0),
            "end3":   h.new_full((B, T), 0.0),
        }
        for cid in super_id.unique().tolist():
            mask = (super_id == int(cid))
            if not mask.any():
                continue
            bank = self.banks[int(cid)]
            hc = h[mask]
            out["start5"][mask] = bank["start5"](hc).to(dtype)
            out["end5"][mask]   = bank["end5"](hc).to(dtype)
            out["start3"][mask] = bank["start3"](hc).to(dtype)
            out["end3"][mask]   = bank["end3"](hc).to(dtype)
        return out


# --------------------------
# Main model
# --------------------------
class BackboneFusionSpan(nn.Module):
    def __init__(
        self,
        ernie_ckpt: str,
        ernie_vocab_root: str,
        ernie_layer_idx: int = 12,
        d_struct: int = 128,
        fuse_mode: str = "sum",
        d_model: Optional[int] = None,
        add_posenc: bool = True,
        shared_layers: int = 0,
        nhead: int = 8,
        dim_ff: int = 512,
        dropout: float = 0.1,
        norm_first: bool = True,
        num_super_classes: int = 4,
        tail_cfg: Optional[Dict[int, Dict[str, Any]]] = None,
        head_cfg: Optional[Dict[int, Dict[str, Any]]] = None,
        finetune_backbone: bool = False,
        device: str = "cuda",
        use_len_head: bool = True,
        use_fb_head: bool = True,
        use_cross_attn: bool = False,
        cross_dim_ff: Optional[int] = None,
        d_backbone: int = 768,  # ERNIE-RNA hidden size
    ):
        super().__init__()
        self.device = torch.device(device)

        # backbone (ERNIE-RNA)
        self.backbone = ErnieRNAFeaturizer(
            pretrained_model_path=ernie_ckpt,
            vocab_root=ernie_vocab_root,
            device=device,
            layer_idx=ernie_layer_idx,
            finetune=finetune_backbone,
        )

        # structure
        self.struct_emb = StructEmbed(d_struct=d_struct)

        # optional cross-attn: structure -> backbone
        self.use_cross_attn = bool(use_cross_attn)
        if self.use_cross_attn:
            self.struct_proj_cross = nn.Linear(d_struct, d_backbone, bias=False)
            self.cross_block = CrossAttnBlock(
                d_model=d_backbone,
                nhead=nhead,
                dim_ff=int(cross_dim_ff if cross_dim_ff is not None else dim_ff),
                dropout=dropout,
                norm_first=norm_first,
            )

        # fusion
        self.fuser = FuseProject(
            d_backbone=d_backbone,
            d_struct=d_struct,
            d_model=d_model,
            fuse_mode=fuse_mode,
            dropout=dropout,
        )
        d_fused = int(self.fuser.out_dim)

        # pos + shared
        self.pos = SinPos(d_fused) if add_posenc else nn.Identity()
        if int(shared_layers) > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=d_fused,
                nhead=nhead,
                dim_feedforward=dim_ff,
                dropout=dropout,
                batch_first=True,
                norm_first=norm_first,
            )
            self.shared = nn.TransformerEncoder(layer, num_layers=int(shared_layers), norm=nn.LayerNorm(d_fused))
        else:
            self.shared = nn.Identity()

        # per-class tails
        tail_cfg = tail_cfg or {}
        self.tails = nn.ModuleList([
            TailEncoder(
                d_model=d_fused,
                nhead=nhead,
                dim_ff=dim_ff,
                num_layers=int(tail_cfg.get(c, {}).get("layers", 0)),
                dropout=dropout,
                norm_first=norm_first,
            )
            for c in range(int(num_super_classes))
        ])

        # per-class heads (span)
        head_cfg = head_cfg or {}
        self.heads = MixedHeadBank(num_super_classes=int(num_super_classes), d_in=d_fused, head_cfg=head_cfg)

        # optional auxiliary heads (keep shapes consistent with your current checkpoints)
        self.use_len_head = bool(use_len_head)
        self.use_fb_head = bool(use_fb_head)

        if self.use_len_head:
            # NOTE: keep EXACTLY as your original code (out=4) to be checkpoint-compatible.
            self.len_head_5 = nn.Linear(d_fused, 4)
            self.len_head_3 = nn.Linear(d_fused, 4)

        if self.use_fb_head:
            self.fb_head_5 = nn.Linear(d_fused, 5)
            self.fb_head_3 = nn.Linear(d_fused, 5)

    def forward(
        self,
        hp_ids: torch.Tensor,     # [B,T]
        st_ids: torch.Tensor,     # [B,T]
        attn_mask: torch.Tensor,  # [B,T] bool
        super_id: torch.Tensor,   # [B]
    ) -> Dict[str, torch.Tensor]:
        B, T = hp_ids.shape

        # A) ids -> RNA strings
        seqs = ids_to_seq_strings(hp_ids, attn_mask)

        # B) backbone features
        r_feat = self.backbone(seqs, T=T)  # [B,T,768]

        # C) structure embedding
        s_feat = self.struct_emb(st_ids)   # [B,T,Ds]

        # D) optional cross-attn: structure biases backbone
        if self.use_cross_attn:
            key_padding_mask = (~attn_mask).bool()
            s_kv = self.struct_proj_cross(s_feat)  # [B,T,768]
            r_feat, _ = self.cross_block(q=r_feat, kv=s_kv, key_padding_mask=key_padding_mask)

        # E) fuse
        z = self.fuser(r_feat, s_feat)
        z = self.pos(z)

        # F) shared encoder
        key_padding_mask = (~attn_mask).bool()
        if not isinstance(self.shared, nn.Identity):
            z = self.shared(z, src_key_padding_mask=key_padding_mask)

        # G) per-class tails
        h_after = z.new_empty(z.shape)
        for cid in super_id.unique().tolist():
            mask = (super_id == int(cid))
            if not mask.any():
                continue
            tail = self.tails[int(cid)]
            h_after[mask] = tail(z[mask], key_padding_mask=key_padding_mask[mask])

        # H) per-class span heads
        out = self.heads(h_after, super_id)

        # I) optional pooled aux heads
        if self.use_len_head or self.use_fb_head:
            seq_feat = _masked_mean(h_after, attn_mask.bool())
            if self.use_len_head:
                out["len5"] = self.len_head_5(seq_feat)  # [B,4]
                out["len3"] = self.len_head_3(seq_feat)  # [B,4]
            if self.use_fb_head:
                out["fb5"] = self.fb_head_5(seq_feat)    # [B,5]
                out["fb3"] = self.fb_head_3(seq_feat)    # [B,5]
        return out


# --------------------------
# Builders / loaders
# --------------------------
def make_model_from_cfg(cfg_model: Dict[str, Any], device: str = "cuda") -> BackboneFusionSpan:
    """
    Build the model from cfg_model (same keys as CFG['model'] in your training file).
    """
    m = BackboneFusionSpan(
        ernie_ckpt=cfg_model["ernie_ckpt"],
        ernie_vocab_root=cfg_model["ernie_vocab_root"],
        ernie_layer_idx=cfg_model.get("ernie_layer_idx", 12),

        d_struct=cfg_model["d_struct"],
        fuse_mode=cfg_model["fuse_mode"],
        d_model=(cfg_model["d_model"] if cfg_model["fuse_mode"] == "concat" else None),

        add_posenc=True,
        shared_layers=cfg_model.get("shared_layers", 0),
        nhead=cfg_model.get("nhead", 8),
        dim_ff=cfg_model.get("dim_ff", 512),
        dropout=cfg_model.get("dropout", 0.1),
        norm_first=cfg_model.get("norm_first", True),

        num_super_classes=cfg_model.get("num_super_classes", 4),
        tail_cfg=cfg_model.get("tail_cfg", {}),
        head_cfg=cfg_model.get("head_cfg", {}),

        finetune_backbone=cfg_model.get("finetune_backbone", False),
        use_cross_attn=cfg_model.get("use_cross_attn", False),
        cross_dim_ff=cfg_model.get("cross_dim_ff", None),

        use_len_head=cfg_model.get("use_len_head", True),
        use_fb_head=cfg_model.get("use_fb_head", True),

        device=device,
    )
    return m.to(torch.device(device))


def load_model_checkpoint(
    ckpt_path: str,
    cfg_model: Optional[Dict[str, Any]] = None,
    device: str = "cuda",
    strict: bool = False,
) -> BackboneFusionSpan:
    """
    Load a checkpoint saved as {"model": state_dict, ...} (same as your training script).

    Returns: model.eval()
    """
    dev = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location=dev)
    cfg = cfg_model if cfg_model is not None else (ckpt.get("cfg", {}) or {}).get("model", None)
    if cfg is None:
        cfg = CFG_MODEL  # fallback

    model = make_model_from_cfg(cfg, device=device)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=strict)
    print(f"[load] {ckpt_path}")
    print(f"        missing={len(missing)} unexpected={len(unexpected)}")
    model.to(dev).eval()
    return model


__all__ = [
    "CFG_MODEL",
    "BackboneFusionSpan",
    "make_model_from_cfg",
    "load_model_checkpoint",
]
