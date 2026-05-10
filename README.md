# miRstring

miRstring is a lightweight toolkit for pre-miRNA inference and amiRNA candidate design. It provides:

- **Gate + span inference**: filter likely pre-miRNA sequences, then predict mature 5p/3p regions.
- **Direct FASTA inference**: predict mature regions directly from a FASTA file.
- **amiRNA batch workflow**: replace guide sequences, fold candidates, score them, and export ranked candidates.

## Repository layout

```text
miRstring/
├── gate_then_span.py              # gate filter + span inference
├── infer_fasta.py                 # direct FASTA span inference
├── batch_ami_pipeline.py          # generate amiRNA bubble candidates
├── bubble_simplified.py           # score and select amiRNA candidates
├── example_111.fa                 # small FASTA example
├── example_ami7.txt               # example amiRNA list
├── viridiplantae_scaffold.json      # plant scaffold JSON
├── metazoa_scaffold.json           # animal scaffold JSON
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

Download all three files from the GitHub Release **v0.2.0** (v2 release) and place them in `checkpoints/`. These are the default paths, so normal commands do not need to pass model paths. If your files are somewhere else, use `--ckpt`, `--backbone-ckpt`, `--head-ckpt`, `--guide-head-ckpt`, or `--guide_head_ckpt`.

```bash
TAG=v0.2.0 OUT_DIR=checkpoints bash scripts/download_checkpoints.sh
```

## Quick start

### 1. Gate + span inference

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

Main outputs:

- `gate_then_span_out/gate.tsv`: gate probabilities.
- `gate_then_span_out/accepted.fasta`: sequences passing the gate.
- `gate_then_span_out/rejected.fasta`: sequences rejected by the gate.
- `gate_then_span_out/span.json`: mature 5p/3p predictions for accepted sequences.

### 2. Direct FASTA span inference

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

Main outputs:

- `ami_e2e_out/step1.with_bubbles.json`: generated bubble candidates.
- `ami_e2e_out/step2.dual_ready.json`: converted model input.
- `ami_e2e_out/step2.inference.json`: scored candidates.
- `ami_e2e_out/step2.selection.json`: selected candidates.

## Notes

- Use `--device cpu` if CUDA is unavailable.
- Use explicit checkpoint arguments only when you do not use the default `checkpoints/` layout.
- Keep large checkpoint files out of Git; publish or transfer them separately.
