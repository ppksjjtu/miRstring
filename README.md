# miRstring

miRstring is a lightweight toolkit for pre-miRNA inference and amiRNA candidate design. It provides:

- **Gate + span inference**: filter likely pre-miRNA sequences, then predict mature 5p/3p regions.
- **Guide-arm judgement**: use the guide-head checkpoint to judge whether the mature guide is on the 5p or 3p arm.
- **Direct FASTA inference**: predict mature regions directly from a FASTA file.
- **amiRNA batch workflow**: replace guide sequences, fold candidates, score them, and export ranked candidates.

## Repository layout

```text
miRstring/
├── gate_then_span.py              # gate filter + span inference
├── infer_fasta.py                 # direct FASTA span + guide-arm inference
├── batch_ami_pipeline.py          # generate amiRNA bubble candidates
├── bubble_simplified.py           # score and select amiRNA candidates
├── example_111.fa                 # small FASTA example
├── example_ami7.txt               # example amiRNA list
├── viridiplantae_scaffold.json    # plant scaffold JSON
├── metazoa_scaffold.json          # animal scaffold JSON
└── checkpoints/                   # put model .pth files here
```

## Installation

```bash
conda env create -f environment.yml
conda activate miRstring
```

The pipeline uses PyTorch and ViennaRNA. If RNA folding fails, check that either the Python `RNA` package or the `RNAfold` command is available.

## Model checkpoints

Do **not** commit model weights to Git. Put the `.pth` files in this folder:

```text
miRstring/checkpoints/
├── best_model.pth        # backbone/span model
├── best_head_qua.pth     # precursor/gate head
└── best_head_guide.pth   # guide-arm head
```

Download the checkpoint archive from the GitHub Release **v1.0.0** and place or extract the `.pth` files into `checkpoints/`. These are the default paths, so normal commands do not need to pass model paths. If your files are somewhere else, use `--ckpt`, `--backbone-ckpt`, `--head-ckpt`, `--guide-head-ckpt`, or `--guide_head_ckpt`.

```bash
TAG=v1.0.0 OUT_DIR=checkpoints bash scripts/download_checkpoints.sh
```

## Quick start

### 1. Gate + span + guide-arm judgement

```bash
python gate_then_span.py \
  --fasta example_111.fa \
  --outdir gate_then_span_out \
  --device cuda \
  --threshold 0.5
```

Key parameters:

- `--fasta`: input FASTA file.
- `--outdir`: output folder.
- `--device`: `cuda` or `cpu`.
- `--threshold`: gate probability cutoff for keeping pre-miRNA candidates.
- `--batch-size`: batch size for gate and default span inference.
- `--guide-head-ckpt`: guide-arm judgement head. The default is `checkpoints/best_head_guide.pth`.
- `--no-span`: run only the precursor gate and skip mature-span and guide-arm judgement.

Main outputs:

- `gate_then_span_out/gate.tsv`: gate probabilities.
- `gate_then_span_out/accepted.fasta`: sequences passing the gate.
- `gate_then_span_out/rejected.fasta`: sequences rejected by the gate.
- `gate_then_span_out/span.json`: mature 5p/3p predictions for accepted sequences. When `--guide-head-ckpt` is available, each record also contains `guide_pred` with `guide_arm`, `star_arm`, `guide_seq`, `star_seq`, `guide_is_5p_prob`, and `guide_is_3p_prob`.

Example `guide_pred` fragment:

```json
{
  "guide_pred": {
    "guide_is_5p_prob": 0.87,
    "guide_is_3p_prob": 0.13,
    "guide_arm": "5p",
    "star_arm": "3p",
    "guide_seq": "...",
    "star_seq": "..."
  }
}
```

If you want gate-only behaviour, pass `--no-span`. In that mode no guide-arm judgement is produced because `infer_fasta.py` is not run.

### 2. Direct FASTA span + guide-arm inference

```bash
python infer_fasta.py \
  --fasta example_111.fa \
  --out out.json \
  --device cuda \
  --batch_size 8
```

Key parameters:

- `--fasta`: input FASTA file.
- `--out`: output JSON file.
- `--device`: `cuda` or `cpu`.
- `--batch_size`: inference batch size.
- `--super_id`: model crop/task id, default `0`.
- `--guide_head_ckpt`: guide-arm judgement head. The default is `checkpoints/best_head_guide.pth`. To disable guide-arm judgement, pass an empty value such as `--guide_head_ckpt ""`.

The output JSON always includes:

- `pred`: predicted inclusive indices for mature 5p/3p spans (`s5`, `e5`, `s3`, `e3`).
- `pred_prob`: model probabilities for the selected span boundaries.
- `pred_seq`: extracted `mature_5p` and `mature_3p` sequences.

When the guide head is enabled, the output also includes `guide_pred`:

- `guide_is_5p_prob`: probability that the guide is the predicted 5p mature sequence.
- `guide_is_3p_prob`: `1 - guide_is_5p_prob`.
- `guide_arm`: `5p` if `guide_is_5p_prob >= 0.5`, otherwise `3p`.
- `star_arm`: the opposite arm.
- `guide_seq`: `mature_5p` or `mature_3p` according to `guide_arm`.
- `star_seq`: the opposite mature sequence.

### 3. amiRNA end-to-end workflow

```bash
bash scripts/run_ami_e2e.sh \
  --mode viridiplantae \
  --ami-file example_ami7.txt \
  --out-dir ami_e2e_out \
  --device cuda
```

Use `--mode metazoa` to run the animal scaffold instead.

Key parameters:

- `--mode`: scaffold mode, either `viridiplantae` (uses `viridiplantae_scaffold.json`) or `metazoa` (uses `metazoa_scaffold.json`).
- `--in-json`: optional custom pri-miRNA JSON; when set, it overrides `--mode`.
- `--ami-file`: amiRNA sequence list.
- `--out-dir`: output folder.
- `--max-k`: maximum bubble count to keep during candidate generation.
- `--family-topn`: top candidates retained per family.
- `--global-topk`: top candidates retained globally.

Guide handling in this workflow is different from direct FASTA guide-head judgement:

- `batch_ami_pipeline.py` inserts each `ami_seq` as the designed guide sequence and records it under `ami_edit.ami_seq`.
- `bubble_simplified.py` determines the candidate guide arm by checking whether `ami_edit.ami_seq` matches the true 5p span or the true 3p span in the generated precursor.
- The candidate `score` is computed from the true boundary probabilities on that detected guide arm. If the guide arm cannot be matched, `score` is `null` and the candidate is not selected by the top-candidate filter.

Main outputs:

- `ami_e2e_out/step1.with_bubbles.json`: generated bubble candidates, including `ami_edit.ami_seq` metadata.
- `ami_e2e_out/step2.dual_ready.json`: converted model input.
- `ami_e2e_out/step2.inference.json`: scored candidates, including `guide_arm`, `score`, and `meta.ami_seq`.
- `ami_e2e_out/step2.selection.json`: selected candidates.

## Notes

- Use `--device cpu` if CUDA is unavailable.
- Use explicit checkpoint arguments only when you do not use the default `checkpoints/` layout.
- Keep large checkpoint files out of Git; publish or transfer them separately.
