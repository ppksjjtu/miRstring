import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import importlib
import torch
from torch import nn
from torch.utils.data import DataLoader

from utils_premirna_binary import (
    PremirnaBinaryDataset,
    build_vocab_from_cfg,
    collate_fn,
    compute_metrics,
    load_audit_val_ids,
    load_pos_samples,
    normalize_seq,
    read_fasta,
    set_seed,
    setup_logger,
    split_train_val,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train pre-miRNA binary classifier head")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--pos-json", type=Path, required=True)
    parser.add_argument("--neg-fasta", type=Path, required=True)
    parser.add_argument("--backbone-ckpt", type=Path, required=True)
    parser.add_argument("--backbone-module", type=str, default="model_rinal_1_27")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save-best-by", type=str, choices=["auc", "loss"], default="auc")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--amp", action="store_true")
    return parser.parse_args()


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


def build_samples(pos_json: Path, neg_fasta: Path) -> Tuple[list, list]:
    pos_samples = load_pos_samples(pos_json)
    for sample in pos_samples:
        sample["label"] = 1

    neg_samples = []
    for name, seq in read_fasta(neg_fasta):
        seq = normalize_seq(seq)
        neg_samples.append(
            {
                "pri_seq": seq,
                "pri_structure": "." * len(seq),
                "label": 0,
                "id": name,
            }
        )
    return pos_samples, neg_samples


def evaluate(
    model,
    head,
    loader: DataLoader,
    device: torch.device,
    ids_to_seq_strings_fn,
) -> Tuple[float, Dict[str, float]]:
    head.eval()
    all_probs = []
    all_labels = []
    losses = []
    loss_fn = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for batch in loader:
            hp_ids = batch["hp_ids"].to(device)
            st_ids = batch["st_ids"].to(device)
            attn_mask = batch["attn_mask"].to(device)
            labels = batch["labels"].to(device)

            z = extract_shared_repr(model, hp_ids, st_ids, attn_mask, ids_to_seq_strings_fn)
            seq_emb = masked_mean(z, attn_mask)
            logits = head(seq_emb)
            loss = loss_fn(logits, labels)
            probs = torch.sigmoid(logits)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            losses.append(loss.item())
    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)
    metrics = compute_metrics(y_true, y_prob)
    return float(np.mean(losses)), metrics


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    log_path = args.outdir / "train.log"
    logger = setup_logger(log_path)
    set_seed(args.seed)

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

    pos_samples, neg_samples = build_samples(args.pos_json, args.neg_fasta)
    audit_ids = load_audit_val_ids(args.data_dir / "audit_samples.json")
    train_samples, val_samples = split_train_val(
        pos_samples, neg_samples, audit_ids, args.seed, args.val_ratio
    )

    train_dataset = PremirnaBinaryDataset(train_samples, hp_vocab, st_vocab, max_len)
    val_dataset = PremirnaBinaryDataset(val_samples, hp_vocab, st_vocab, max_len)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn
    )

    from modeling_rinal_min import ids_to_seq_strings as ids_to_seq_strings_fn

    first_batch = next(iter(train_loader))
    with torch.no_grad():
        z = extract_shared_repr(
            model,
            first_batch["hp_ids"].to(device),
            first_batch["st_ids"].to(device),
            first_batch["attn_mask"].to(device),
            ids_to_seq_strings_fn,
        )
    in_dim = z.shape[-1]
    head = ClassifierHead(in_dim, args.hidden_dim, args.dropout).to(device)

    pos_count = sum(int(sample["label"]) for sample in train_samples)
    neg_count = len(train_samples) - pos_count
    pos_weight = torch.tensor(neg_count / max(pos_count, 1), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    logger.info("Training samples: %d", len(train_samples))
    logger.info("Validation samples: %d", len(val_samples))
    logger.info("Pos weight: %.4f", pos_weight.item())
    logger.info("Head in_dim: %d", in_dim)

    best_metric = -float("inf") if args.save_best_by == "auc" else float("inf")
    best_path = args.outdir / "best_head.pth"

    for epoch in range(1, args.epochs + 1):
        head.train()
        epoch_losses = []
        for batch in train_loader:
            hp_ids = batch["hp_ids"].to(device)
            st_ids = batch["st_ids"].to(device)
            attn_mask = batch["attn_mask"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad()
            with torch.no_grad():
                z = extract_shared_repr(
                    model, hp_ids, st_ids, attn_mask, ids_to_seq_strings_fn
                )
                seq_emb = masked_mean(z, attn_mask)
            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = head(seq_emb)
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_losses.append(loss.item())

        val_loss, metrics = evaluate(model, head, val_loader, device, ids_to_seq_strings_fn)
        log_metrics = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)),
            "val_loss": val_loss,
            **metrics,
        }
        logger.info("Epoch %d metrics: %s", epoch, json.dumps(log_metrics, ensure_ascii=False))

        metric_value = metrics.get("roc_auc", float("nan"))
        if args.save_best_by == "auc":
            improved = metric_value == metric_value and metric_value > best_metric
        else:
            improved = val_loss < best_metric

        if improved:
            best_metric = metric_value if args.save_best_by == "auc" else val_loss
            payload = {
                "head": head.state_dict(),
                "cfg": vars(args),
                "backbone_ckpt": str(args.backbone_ckpt),
                "metric": best_metric,
            }
            torch.save(payload, best_path)
            logger.info("Saved best head to %s", best_path)

    summary = {
        "best_metric": best_metric,
        "save_best_by": args.save_best_by,
        "backbone_ckpt": str(args.backbone_ckpt),
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
