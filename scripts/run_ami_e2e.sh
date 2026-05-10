#!/usr/bin/env bash
set -euo pipefail

# 一步完成 amiRNA 端到端批处理：
# 1) batch_ami_pipeline.py 生成 bubble JSON
# 2) bubble_simplified.py 推理并导出筛选结果

MODE="viridiplantae"
IN_JSON=""
AMI_FILE="example_ami7.txt"
CKPT="checkpoints/best_model.pth"
OUT_DIR="ami_e2e_out"
MAX_K="8"
RNAFOLD_BATCH="256"
RANK_MODE="delta_then_hamming"
DEVICE="cuda"
BATCH_SIZE="64"
NUM_WORKERS="2"
FAMILY_TOPN="3"
GLOBAL_TOPK="200"
REQUIRE_BOTH_ARMS=0
NO_AMP=0

usage() {
  cat <<USAGE
Usage: bash scripts/run_ami_e2e.sh [options]

Options:
  --mode <name>             选择 scaffold 模式：viridiplantae 或 metazoa（default: viridiplantae）
  --in-json <path>           自定义输入 pri JSON（可选；设置后覆盖 --mode）
  --ami-file <path>          ami 列表文件（default: example_ami7.txt）
  --ckpt <path>              模型 checkpoint（default: checkpoints/best_model.pth）
  --out-dir <path>           输出目录（default: ami_e2e_out）
  --max-k <int>              batch_ami_pipeline 的 max_k（default: 8）
  --rnafold-batch <int>      batch_ami_pipeline 的 rnafold_batch（default: 256）
  --rank-mode <mode>         delta_then_hamming | hamming_then_delta
  --device <cuda|cpu>        推理设备（default: cuda）
  --batch-size <int>         bubble_simplified batch size（default: 64）
  --num-workers <int>        bubble_simplified workers（default: 2）
  --family-topn <int>        每个 family 保留数量（default: 3）
  --global-topk <int>        全局保留数量（default: 200）
  --require-both-arms        dual_ready 转换要求 5p/3p 都有效
  --no-amp                   关闭 AMP
  -h, --help                 显示帮助
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2;;
    --in-json) IN_JSON="$2"; shift 2;;
    --ami-file) AMI_FILE="$2"; shift 2;;
    --ckpt) CKPT="$2"; shift 2;;
    --out-dir) OUT_DIR="$2"; shift 2;;
    --max-k) MAX_K="$2"; shift 2;;
    --rnafold-batch) RNAFOLD_BATCH="$2"; shift 2;;
    --rank-mode) RANK_MODE="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --batch-size) BATCH_SIZE="$2"; shift 2;;
    --num-workers) NUM_WORKERS="$2"; shift 2;;
    --family-topn) FAMILY_TOPN="$2"; shift 2;;
    --global-topk) GLOBAL_TOPK="$2"; shift 2;;
    --require-both-arms) REQUIRE_BOTH_ARMS=1; shift;;
    --no-amp) NO_AMP=1; shift;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown option: $1"; usage; exit 2;;
  esac
done

if [[ -z "$IN_JSON" ]]; then
  case "$MODE" in
    viridiplantae) IN_JSON="viridiplantae_scaffold.json";;
    metazoa) IN_JSON="metazoa_scaffold.json";;
    *)
      echo "Unknown mode: $MODE (expected: viridiplantae or metazoa)" >&2
      usage
      exit 2
      ;;
  esac
fi

if [[ ! -f "$IN_JSON" ]]; then
  echo "[ERROR] Input JSON not found: $IN_JSON" >&2
  exit 1
fi

echo "[CONFIG] mode=$MODE"
echo "[CONFIG] in_json=$IN_JSON"

mkdir -p "$OUT_DIR"

STEP1_JSON="$OUT_DIR/step1.with_bubbles.json"
DUAL_READY_JSON="$OUT_DIR/step2.dual_ready.json"
INFER_JSON="$OUT_DIR/step2.inference.json"
SELECTION_JSON="$OUT_DIR/step2.selection.json"
LOG_FILE="$OUT_DIR/step1.log"

echo "[STEP1] Running batch_ami_pipeline.py ..."
python batch_ami_pipeline.py \
  --in_json "$IN_JSON" \
  --ami_file "$AMI_FILE" \
  --out_dir "$OUT_DIR" \
  --max_k "$MAX_K" \
  --rnafold_batch "$RNAFOLD_BATCH" \
  --rank_mode "$RANK_MODE" \
  --log_file "$LOG_FILE"

if [[ -f "$OUT_DIR/all_ami_with_bubbles.json" ]]; then
  cp "$OUT_DIR/all_ami_with_bubbles.json" "$STEP1_JSON"
else
  echo "[ERROR] Step1 output not found: $OUT_DIR/all_ami_with_bubbles.json" >&2
  exit 1
fi

echo "[STEP2] Running bubble_simplified.py ..."
CMD=(python bubble_simplified.py
  --ckpt "$CKPT"
  --input-json "$STEP1_JSON"
  --generated-dual-ready-json "$DUAL_READY_JSON"
  --device "$DEVICE"
  --batch-size "$BATCH_SIZE"
  --num-workers "$NUM_WORKERS"
  --family-topn "$FAMILY_TOPN"
  --global-topk "$GLOBAL_TOPK"
  --inference-out "$INFER_JSON"
  --selection-out "$SELECTION_JSON"
)

if [[ "$REQUIRE_BOTH_ARMS" -eq 1 ]]; then
  CMD+=(--require-both-arms)
fi
if [[ "$NO_AMP" -eq 1 ]]; then
  CMD+=(--no-amp)
fi

"${CMD[@]}"

echo "[DONE] amiRNA e2e pipeline finished."
echo "  Step1 JSON:      $STEP1_JSON"
echo "  Dual ready JSON: $DUAL_READY_JSON"
echo "  Inference JSON:  $INFER_JSON"
echo "  Selection JSON:  $SELECTION_JSON"
