import argparse
import importlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from utils_premirna_binary import (
    PremirnaBinaryDataset,
    build_vocab_from_cfg,
    collate_fn,
    normalize_seq,
    read_fasta,
)


class ClassifierHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=x.dtype)
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (x * mask.unsqueeze(-1)).sum(dim=1) / denom


def extract_shared_repr(model, hp_ids, st_ids, attn_mask, ids_to_seq_strings_fn):
    seq_strs = ids_to_seq_strings_fn(hp_ids)
    h_backbone = model.backbone(seq_strs)
    h_struct = model.struct_emb(st_ids)
    z = model.fuser(h_backbone, h_struct)
    if getattr(model, "add_posenc", False):
        z = model.pos(z)
    shared = getattr(model, "shared", None)
    if shared is not None and not isinstance(shared, nn.Identity):
        z = shared(z, src_key_padding_mask=~attn_mask)
    return z


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer pre-miRNA binary classifier")
    parser.add_argument("--backbone-ckpt", type=Path, required=True)
    parser.add_argument("--backbone-module", type=str, default="model_rinal_1_27")
    parser.add_argument("--head-ckpt", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def load_backbone(backbone_ckpt: Path, device: torch.device, backbone_module: str):
    ckpt = torch.load(backbone_ckpt, map_location="cpu")
    if isinstance(ckpt, dict) and "cfg" in ckpt:
        cfg = ckpt["cfg"]
    elif isinstance(ckpt, dict) and "config" in ckpt:
        cfg = ckpt["config"]
    else:
        cfg = {}

    module = importlib.import_module(backbone_module)
    model = module.BackboneFusionSpan(cfg)
    state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, cfg


def build_samples_from_fasta(path: Path) -> Tuple[List[Dict], List[str]]:
    records = read_fasta(path)
    samples = []
    names = []
    for name, seq in records:
        seq = normalize_seq(seq)
        samples.append({"pri_seq": seq, "pri_structure": "." * len(seq), "label": 0})
        names.append(name)
    return samples, names


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model, cfg = load_backbone(args.backbone_ckpt, device, args.backbone_module)

    max_len = cfg.get("data", {}).get("max_len", 250)
    hp_vocab = build_vocab_from_cfg(
        cfg, "hp_vocab", {"<pad>": 0, "A": 1, "U": 2, "C": 3, "G": 4, "N": 5}
    )
    st_vocab = build_vocab_from_cfg(
        cfg,
        "st_vocab",
        {"<pad>": 0, ".": 1, "(": 2, ")": 3, "[": 4, "]": 5, "{": 6, "}": 7},
    )

    head_payload = torch.load(args.head_ckpt, map_location="cpu")
    head_state = head_payload.get("head", head_payload)
    hidden_dim = head_payload.get("cfg", {}).get("hidden_dim", 256)
    dropout = head_payload.get("cfg", {}).get("dropout", 0.2)

    from modeling_rinal_min import ids_to_seq_strings as ids_to_seq_strings_fn

    samples, names = build_samples_from_fasta(args.fasta)
    dataset = PremirnaBinaryDataset(samples, hp_vocab, st_vocab, max_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    first_batch = next(iter(loader))
    with torch.no_grad():
        z = extract_shared_repr(
            model,
            first_batch["hp_ids"].to(device),
            first_batch["st_ids"].to(device),
            first_batch["attn_mask"].to(device),
            ids_to_seq_strings_fn,
        )
    in_dim = z.shape[-1]
    head = ClassifierHead(in_dim, hidden_dim, dropout).to(device)
    head.load_state_dict(head_state)
    head.eval()

    all_probs: List[float] = []
    with torch.no_grad():
        for batch in loader:
            hp_ids = batch["hp_ids"].to(device)
            st_ids = batch["st_ids"].to(device)
            attn_mask = batch["attn_mask"].to(device)
            z = extract_shared_repr(model, hp_ids, st_ids, attn_mask, ids_to_seq_strings_fn)
            seq_emb = masked_mean(z, attn_mask)
            logits = head(seq_emb)
            probs = torch.sigmoid(logits).cpu().numpy().tolist()
            all_probs.extend(probs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["name\tprobability"]
    for name, prob in zip(names, all_probs):
        lines.append(f"{name}\t{prob:.6f}")
    args.out.write_text("\n".join(lines))

    summary = {
        "backbone_ckpt": str(args.backbone_ckpt),
        "head_ckpt": str(args.head_ckpt),
        "num_samples": len(names),
    }
    (args.out.parent / "infer_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
