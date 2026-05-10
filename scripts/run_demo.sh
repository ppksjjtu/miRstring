#!/usr/bin/env bash
set -euo pipefail

# 面向新手的一键 demo 脚本。
# 默认流程：
#  1) 校验环境与 checkpoint
#  2) 跑 gate_then_span（可选联动 infer_fasta）
#
# 用法：
#   bash scripts/run_demo.sh
#   bash scripts/run_demo.sh --device cpu --no-amp
#   bash scripts/run_demo.sh --fasta example_111.fa --outdir demo_out --checkpoints-dir checkpoints

FASTA="example_111.fa"
OUTDIR="demo_out"
CHECKPOINTS_DIR="checkpoints"
BACKBONE_CKPT=""
HEAD_CKPT=""
GUIDE_HEAD_CKPT=""
DEVICE=""
THRESHOLD="0.5"
BATCH_SIZE="8"
RUN_SPAN=1
USE_AMP=1
SUPER_ID="0"

usage() {
  cat <<USAGE
Usage: bash scripts/run_demo.sh [options]

Options:
  --fasta <path>              Input fasta (default: example_111.fa)
  --outdir <path>             Output directory (default: demo_out)
  --checkpoints-dir <path>    Checkpoint folder (default: checkpoints)
  --backbone-ckpt <path>      Override backbone checkpoint path
  --head-ckpt <path>          Override head checkpoint path
  --device <cuda|cpu>         Inference device (auto-detect by default)
  --threshold <float>         Gate threshold (default: 0.5)
  --batch-size <int>          Span batch size (default: 8)
  --super-id <int>            super_id for infer_fasta (default: 0)
  --guide-head-ckpt <path>    Override guide arm head checkpoint path
  --no-span                   Run gate only, skip span step
  --no-amp                    Disable AMP
  -h, --help                  Show help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fasta) FASTA="$2"; shift 2;;
    --outdir) OUTDIR="$2"; shift 2;;
    --checkpoints-dir) CHECKPOINTS_DIR="$2"; shift 2;;
    --backbone-ckpt) BACKBONE_CKPT="$2"; shift 2;;
    --head-ckpt) HEAD_CKPT="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --threshold) THRESHOLD="$2"; shift 2;;
    --batch-size) BATCH_SIZE="$2"; shift 2;;
    --super-id) SUPER_ID="$2"; shift 2;;
    --guide-head-ckpt) GUIDE_HEAD_CKPT="$2"; shift 2;;
    --no-span) RUN_SPAN=0; shift;;
    --no-amp) USE_AMP=0; shift;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown option: $1"; usage; exit 2;;
  esac
done

if [[ -z "$BACKBONE_CKPT" ]]; then
  BACKBONE_CKPT="${CHECKPOINTS_DIR}/best_model.pth"
fi
if [[ -z "$HEAD_CKPT" ]]; then
  HEAD_CKPT="${CHECKPOINTS_DIR}/best_head_qua.pth"
fi
if [[ -z "$GUIDE_HEAD_CKPT" ]]; then
  GUIDE_HEAD_CKPT="${CHECKPOINTS_DIR}/best_head_guide.pth"
fi

if [[ -z "$DEVICE" ]]; then
  if python - <<'PY'
try:
    import torch
    raise SystemExit(0 if torch.cuda.is_available() else 1)
except Exception:
    raise SystemExit(1)
PY
  then
    DEVICE="cuda"
  else
    DEVICE="cpu"
  fi
fi

mkdir -p "$OUTDIR"

echo "[INFO] Running environment checks..."
python scripts/check_env.py \
  --checkpoints-dir "$CHECKPOINTS_DIR" \
  --required "$(basename "$BACKBONE_CKPT")" "$(basename "$HEAD_CKPT")" "$(basename "$GUIDE_HEAD_CKPT")" \
  --strict

echo "[INFO] FASTA=$FASTA"
echo "[INFO] BACKBONE_CKPT=$BACKBONE_CKPT"
echo "[INFO] HEAD_CKPT=$HEAD_CKPT"
echo "[INFO] DEVICE=$DEVICE"
echo "[INFO] OUTDIR=$OUTDIR"
echo "[INFO] GUIDE_HEAD_CKPT=$GUIDE_HEAD_CKPT"

AMP_FLAG=""
if [[ "$USE_AMP" -eq 1 && "$DEVICE" == "cuda" ]]; then
  AMP_FLAG="--amp"
fi

if [[ "$RUN_SPAN" -eq 1 ]]; then
  GUIDE_FLAG=" --guide_head_ckpt ${GUIDE_HEAD_CKPT}"
  SPAN_CMD="python infer_fasta.py --ckpt {backbone_ckpt} --fasta {fasta} --out ${OUTDIR}/demo.infer.json --device ${DEVICE} --super_id ${SUPER_ID} --batch_size ${BATCH_SIZE}${GUIDE_FLAG}"
  echo "[INFO] Running gate + span linked demo..."
  python gate_then_span.py \
    --fasta "$FASTA" \
    --backbone-ckpt "$BACKBONE_CKPT" \
    --head-ckpt "$HEAD_CKPT" \
    --guide-head-ckpt "$GUIDE_HEAD_CKPT" \
    --outdir "$OUTDIR" \
    --device "$DEVICE" \
    --threshold "$THRESHOLD" \
    $AMP_FLAG \
    --span-cmd "$SPAN_CMD"
else
  echo "[INFO] Running gate-only demo..."
  python gate_then_span.py \
    --fasta "$FASTA" \
    --backbone-ckpt "$BACKBONE_CKPT" \
    --head-ckpt "$HEAD_CKPT" \
    --guide-head-ckpt "$GUIDE_HEAD_CKPT" \
    --outdir "$OUTDIR" \
    --device "$DEVICE" \
    --threshold "$THRESHOLD" \
    --no-span \
    $AMP_FLAG
fi

echo "[DONE] Demo finished. Output directory: $OUTDIR"
