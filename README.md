# miRstring

一个面向 pre-miRNA / amiRNA 设计与推理的工具仓库，包含：

- **gate + span 两阶段推理**：先做 pre-miRNA 过滤（gate），再做 5p/3p 边界定位（span）。
- **FASTA 直接推理**：对输入前体序列直接预测 mature 区间。
- **amiRNA 批处理流程**：批量替换 guide、做 bubblefold（RNAfold 约束），再打分筛选候选。

> 本 README 严格基于仓库脚本真实 `argparse` 参数与代码默认行为编写。

---

## 目录

- [Overview / What this repo does](#overview--what-this-repo-does)
- [Repository Layout](#repository-layout)
- [Installation (Conda)](#installation-conda)
- [Download checkpoints (Release assets)](#download-checkpoints-release-assets)
- [Quickstart](#quickstart)
- [Minimal Example（用 example_111.fa）](#minimal-example用-example_111fa)
- [Detailed Usage（逐脚本参数说明）](#detailed-usage逐脚本参数说明)
  - [1) gate_then_span.py](#1-gate_then_spanpy)
  - [2) infer_fasta.py](#2-infer_fastapy)
  - [3) bubble_simplified.py](#3-bubble_simplifiedpy)
  - [4) batch_ami_pipeline.py](#4-batch_ami_pipelinepy)
- [Workflows](#workflows)
  - [Workflow A: gate_then_span 基础用法](#workflow-a-gate_then_span-基础用法)
  - [Workflow B: infer_fasta 基础用法](#workflow-b-infer_fasta-基础用法)
  - [Workflow C: gate_then_span + span_cmd 联动](#workflow-c-gate_then_span--span_cmd-联动)
  - [Workflow D: amiRNA 端到端批处理（一键脚本）](#workflow-d-amirna-端到端批处理一键脚本)
- [Outputs（文件与字段解释）](#outputs文件与字段解释)
- [CPU fallback 示例](#cpu-fallback-示例)
- [Best Practices（权重与 Git）](#best-practices权重与-git)
- [Troubleshooting / FAQ](#troubleshooting--faq)

---

## Overview / What this repo does

本仓库核心脚本：

1. `gate_then_span.py`  
   输入 FASTA，先折叠结构 + 二分类 gate（是否像 pre-miRNA），筛过后可自动调用 span 命令。

2. `infer_fasta.py`  
   输入 FASTA，自动 RNAfold（Python `RNA` 优先，否则 `RNAfold` 命令），直接输出每条序列 5p/3p 起止预测和概率。

3. `batch_ami_pipeline.py`  
   对一个 pri-miRNA JSON + 多条 amiRNA 序列批处理：替换 guide、严格 Watson-Crick 配对修复、RNAfold 约束 bubble 搜索。

4. `bubble_simplified.py`  
   对 Step1/Step2 生成的带 bubble 信息 JSON 进行推理、计算 score、按 family/global 规则筛选。

---

## Repository Layout

```text
miRstring/
├── environment.yml
├── gate_then_span.py
├── infer_fasta.py
├── bubble_simplified.py
├── batch_ami_pipeline.py
├── modeling_rinal_min.py
├── utils_premirna_binary.py
├── example_111.fa                                      # 最小可跑示例 FASTA
├── plant_conserved.m2_pri.nonstarU_21nt.json  # ami 批处理输入示例
├── example_ami7.txt                                    # ami 列表示例
├── gate_then_span_out/                         # 示例输出目录
└── scripts/
    ├── download_checkpoints.bat
    ├── run_demo.sh
    └── run_ami_e2e.sh
```

---

## Installation (Conda)

### 1) Clone

```bash
git clone <your_repo_url>
cd miRstring
```

### 2) 创建 Conda 环境

仓库仅发现 **根目录** `environment.yml`（没有 `env/*.yml` 版本），因此默认使用它：

```bash
conda env create -f environment.yml
conda activate miRstring
```

> 注意：当前 `environment.yml` 第一行包含了一个 shell 提示符文本：
> 
> ```yaml
> (miRstring) [faye-valentine@sylogin4 AAA整理-new]$ cat environment.yml
> ```
> 
> 如果你本地 `conda env create` 解析失败，请删除这一行后再创建环境。

### 3) 依赖检查

```bash
python -c "import torch; print(torch.__version__)"
python -c "import RNA; print('ViennaRNA python binding OK')"
RNAfold --version
```

`infer_fasta.py` / `gate_then_span.py` 都依赖 RNA 二级结构；推荐安装 ViennaRNA（环境文件已包含 `viennarna`）。

---

## Download checkpoints (Release assets)

> **不要把大模型权重提交到 Git 仓库。**  
> 请从 **GitHub Release assets**（或其他对象存储）下载到本地。

推荐目录约定：

```text
miRstring/
├── checkpoints/
│   ├── best_model.pth      # backbone/span 模型
│   └── best_head.pth       # gate head
└── ...
```

### Windows（仓库内已有脚本）

```bat
scripts\download_checkpoints.bat
```

该脚本使用 `gh release download` 拉取 release 资产并解压。使用前请确认：

- 已安装并登录 `gh` CLI
- `TAG` / `REPO` 与你实际发布仓库一致

### Linux/macOS（建议）

Linux/macOS 可直接使用：

```bash
bash scripts/download_checkpoints.sh
```

可通过环境变量覆盖默认发布源：

```bash
REPO=<owner/repo> TAG=<tag> OUT_DIR=checkpoints bash scripts/download_checkpoints.sh
```

---

## Quickstart

最短可复制流程（以 `example_111.fa` 为例）：

```bash
conda activate miRstring
mkdir -p checkpoints
# 手动放置 checkpoints/best_model.pth 和 checkpoints/best_head.pth
python gate_then_span.py --fasta example_111.fa --backbone-ckpt checkpoints/best_model.pth --head-ckpt checkpoints/best_head.pth --outdir gate_then_span_out --device cuda --threshold 0.5 --amp
```

如果你只想直接跑 span 推理：

```bash
python infer_fasta.py --ckpt checkpoints/best_model.pth --fasta example_111.fa --out out.json --super_id 0 --device cuda --batch_size 8
```

---

## Minimal Example（用 example_111.fa）

### Example 1：Gate + Span（两步串联）

```bash
python gate_then_span.py \
  --fasta example_111.fa \
  --backbone-ckpt checkpoints/best_model.pth \
  --head-ckpt checkpoints/best_head.pth \
  --outdir gate_then_span_out \
  --device cuda \
  --threshold 0.5 \
  --amp \
  --span-cmd "python infer_fasta.py --ckpt {backbone_ckpt} --fasta {fasta} --out {outdir}/111.json --device cuda --super_id 0 --batch_size 8"
```

### Example 2：仅 Span

```bash
python infer_fasta.py \
  --ckpt checkpoints/best_model.pth \
  --fasta example_111.fa \
  --out 111.json \
  --super_id 0 \
  --device cuda \
  --batch_size 8
```

---



## 一键 Demo（新手推荐）

仓库提供脚本：

```bash
bash scripts/run_demo.sh
```

该脚本会自动：

1. 调用 `scripts/check_env.py` 校验 checkpoint 与基础依赖
2. 自动选择设备（有 CUDA 则 `cuda`，否则 `cpu`）
3. 执行 `gate_then_span.py`，默认联动 `infer_fasta.py`

常见变体：

```bash
# CPU + 关闭 AMP
bash scripts/run_demo.sh --device cpu --no-amp

# 仅跑 gate，不联动 span
bash scripts/run_demo.sh --no-span

# 联动 span 时增加 guide head（输出会带 guide_pred 字段）
bash scripts/run_demo.sh --guide-head-ckpt checkpoints/head.pth
```


## Detailed Usage（逐脚本参数说明）

## 1) gate_then_span.py

### 作用

- 读取 FASTA
- 对每条序列 RNAfold
- 用 `backbone + head` 做 gate 概率预测
- 按阈值输出 `accepted.fasta` / `rejected.fasta`
- （可选）执行 `--span-cmd` 继续跑 span

### 参数表

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---:|---|---|
| `--fasta` | str | 是 | - | 输入 FASTA |
| `--backbone-ckpt` | str | 是 | - | span backbone checkpoint |
| `--head-ckpt` | str | 是 | - | gate head checkpoint |
| `--outdir` | str | 否 | `gate_then_span_out` | 输出目录 |
| `--device` | str | 否 | `cuda` | `cuda` 或 `cpu` |
| `--amp` | flag | 否 | False | 开启 AMP（仅 cuda 有效） |
| `--threshold` | float | 否 | `0.5` | gate 通过阈值 |
| `--batch-size` | int | 否 | `64` | gate 推理 batch size |
| `--max-len` | int | 否 | `250` | 超长序列截断长度 |
| `--fold-backend` | str | 否 | `auto` | `auto/python/cmd` |
| `--rnafold-bin` | str | 否 | `RNAfold` | 当使用 cmd 后端时的 RNAfold 命令路径 |
| `--fold-replace-n` | str | 否 | `A` | 折叠前将 N/歧义碱基替换为该碱基 |
| `--save-folded` | flag | 否 | False | 保存 `folded.tsv`（seq/struct/mfe） |
| `--span-cmd` | str | 否 | `""` | span 阶段 shell 模板命令 |

### 示例

```bash
python gate_then_span.py \
  --fasta example_111.fa \
  --backbone-ckpt checkpoints/best_model.pth \
  --head-ckpt checkpoints/best_head.pth \
  --outdir gate \
  --device cuda \
  --threshold 0.5 \
  --amp
```

---

## 2) infer_fasta.py

### 作用

对 FASTA 序列直接做 span 预测，输出 JSON（每条序列含 5p/3p 起止、概率、预测片段）。  
若额外提供 `--guide_head_ckpt`，会在同一个输出 JSON 中追加 guide/star 判定结果。

### 参数表

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---:|---|---|
| `--ckpt` | str | 是 | - | 模型 checkpoint |
| `--guide_head_ckpt` | str | 否 | `None` | guide arm 分类 head（如 `head.pth`） |
| `--fasta` | str | 是 | - | 输入 FASTA |
| `--out` | str | 是 | - | 输出 JSON 路径 |
| `--super_id` | int | 是 | - | 超类 ID（脚本要求用户显式提供） |
| `--device` | str | 否 | `cuda`（若可用，否则 cpu） | 推理设备 |
| `--batch_size` | int | 否 | `8` | batch size |
| `--max_len` | int | 否 | `1022` | 超长序列将被跳过 |

### 示例

```bash
python infer_fasta.py \
  --ckpt checkpoints/best_model.pth \
  --fasta example_111.fa \
  --out aaa.json \
  --super_id 0 \
  --device cuda \
  --batch_size 8
```

带 guide arm 判定的示例：

```bash
python infer_fasta.py \
  --ckpt checkpoints/best_model.pth \
  --guide_head_ckpt checkpoints/head.pth \
  --fasta example_111.fa \
  --out aaa.with_guide.json \
  --super_id 0 \
  --device cuda \
  --batch_size 8
```

---

## 3) bubble_simplified.py

### 作用

- 可将原始 bubblefold JSON 转为 `dual_ready` 中间格式
- 用 checkpoint 推理 start/end 概率
- 输出 inference 结果（含 `true_prob`, `top1_prob`, `score`）
- 进行 family / global 筛选

### 参数表

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---:|---|---|
| `--ckpt` | str | 是 | - | 模型 checkpoint |
| `--input-json` | str | 二选一 | - | 原始 bubblefold json（未 dual_ready） |
| `--dual-ready-json` | str | 二选一 | - | 已准备好的 dual_ready json |
| `--generated-dual-ready-json` | str | 否 | 自动推导 | 当输入是 `--input-json` 时，自动转换产物路径 |
| `--require-both-arms` | flag | 否 | False | dual_ready 转换时要求 5p/3p 都有效 |
| `--device` | str | 否 | `cuda` | 推理设备 |
| `--batch-size` | int | 否 | `64` | batch size |
| `--num-workers` | int | 否 | `2` | dataloader workers |
| `--no-amp` | flag | 否 | False | 关闭 AMP |
| `--family-topn` | int | 否 | `3` | 每个 family 保留 topN |
| `--global-topk` | int | 否 | `200` | 全局保留 topK |
| `--inference-out` | str | 否 | None | 保存 inference 结果 |
| `--selection-out` | str | 否 | None | 保存筛选结果 |

### 示例

```bash
python bubble_simplified.py \
  --ckpt checkpoints/best_model.pth \
  --input-json batch_out/plant_conserved.m2_pri.nonstarU_21nt.ami_added.bubblefold.NbPDS.1.json \
  --generated-dual-ready-json batch_out/bubblefold.dual_ready.json \
  --batch-size 128 \
  --num-workers 8 \
  --family-topn 3 \
  --global-topk 500 \
  --inference-out batch_out/inference.json \
  --selection-out batch_out/selected.json \
  --require-both-arms
```

---

## 4) batch_ami_pipeline.py

### 作用

批量 amiRNA 生成流程：

1. Step1: guide 替换 + 严格配对修复（A-U/G-C）
2. Step2: bubble 位点穷举 + RNAfold 结构一致性筛选

### 参数表

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---:|---|---|
| `--in_json` | str | 是 | - | 原始 pri JSON |
| `--ami_file` | str | 是 | - | ami 序列列表文件（每行 `name seq` 或仅 `seq`） |
| `--out_dir` | str | 否 | `batch_out` | 输出目录 |
| `--max_k` | int | 否 | `8` | bubble 数 > max_k 时跳过 |
| `--rnafold_batch` | int | 否 | `256` | RNAfold 批量大小 |
| `--rank_mode` | str | 否 | `delta_then_hamming` | `delta_then_hamming` / `hamming_then_delta` |
| `--log_file` | str | 否 | `""` | 日志路径（空则 `out_dir/run.log`） |
| `--log_every` | int | 否 | `50` | 每 N 条记录打印进度 |

### 示例

```bash
python batch_ami_pipeline.py \
  --in_json plant_conserved.m2_pri.nonstarU_21nt.json \
  --ami_file example_ami7.txt \
  --out_dir batch_out \
  --max_k 8 \
  --rnafold_batch 256 \
  --rank_mode delta_then_hamming \
  --log_file batch_out/run.log \
  --log_every 50
```

---

## Workflows

## Workflow A: gate_then_span 基础用法

```bash
python gate_then_span.py \
  --fasta example_111.fa \
  --backbone-ckpt best_model.pth \
  --head-ckpt best_head.pth \
  --outdir gate\
  --device cuda \
  --threshold 0.5 \
  --amp
```

参数解释：

- `--fasta`：输入 pre-miRNA FASTA。
- `--backbone-ckpt`：span/backbone 权重。
- `--head-ckpt`：gate 二分类头权重。
- `--outdir`：输出目录（会写 `gate.tsv`, `accepted.fasta` 等）。
- `--threshold`：`probability >= threshold` 才会进入 accepted。
- `--amp`：仅在 CUDA 下生效。

> 注意：示例中的 `--outdir gate\` 在 bash 下通常建议改成 `--outdir gate`。

---

## Workflow B: infer_fasta 基础用法

```bash
python infer_fasta.py \
  --ckpt best_model.pth \
  --fasta example_111.fa \
  --out  aaa.json \
  --super_id 0 \
  --device cuda \
  --batch_size 8
```

参数解释：

- `--super_id` 必填（脚本中 `required=True`）。
- `--max_len` 默认为 1022；超过将被跳过而不是截断。

---

## Workflow C: gate_then_span + span_cmd 联动

```bash
python gate_then_span.py \
  --fasta example_111.fa \
  --backbone-ckpt best_model.pth \
  --head-ckpt best_head.pth \
  --outdir gate_then_span_out \
  --device cuda \
  --threshold 0.5 \
  --amp \
  --span-cmd "python infer_fasta.py --ckpt {backbone_ckpt} --fasta {fasta} --out {outdir}/111.json --device cuda --super_id 0 --batch_size 8"
```

### `--span-cmd` 模板变量替换规则

`gate_then_span.py` 内部会做：

- `{fasta}` → `accepted.fasta` 的实际路径（例如 `gate_then_span_out/accepted.fasta`）
- `{outdir}` → 你传入的输出目录
- `{backbone_ckpt}` → `--backbone-ckpt` 的值

因此上面的模板最终会变成类似：

```bash
python infer_fasta.py --ckpt checkpoints/best_model.pth --fasta gate_then_span_out/accepted.fasta --out gate_then_span_out/111.json --device cuda --super_id 0 --batch_size 8
```

### gate 与 span 输出如何对应

- gate 阶段：`gate.tsv` 提供每条原始输入序列的 `probability/logit`。  
- gate 阶段：`accepted.fasta` 只包含通过阈值的记录。  
- span 阶段：`111.json`（或你指定的输出）仅对 `accepted.fasta` 中的 ID 进行预测。

所以对应关系是：

1. 用 ID 在 `gate.tsv` 找到概率；
2. 只有通过阈值的 ID 会进入 span JSON。

---

## Workflow D: amiRNA 端到端批处理（一键脚本）

## 推荐：一步完成（新脚本）

```bash
bash scripts/run_ami_e2e.sh \
  --in-json plant_conserved.m2_pri.nonstarU_21nt.json \
  --ami-file example_ami7.txt \
  --ckpt checkpoints/best_model.pth \
  --out-dir ami_e2e_out
```

该脚本会自动串联 `batch_ami_pipeline.py` + `bubble_simplified.py`，输出 Step1/Step2 全部结果。

## 兼容：手动两步模式（高级用户）

### Step 1: 用 `batch_ami_pipeline.py` 生成带 bubblefold 的 JSON

```bash
nohup python batch_ami_pipeline.py \
  --in_json plant_conserved.m2_pri.nonstarU_21nt.json \
  --ami_file example_ami7.txt \
  --out_dir batch_out \
  --max_k 8 \
  --rnafold_batch 256 \
  --rank_mode delta_then_hamming \
  --log_file batch_out/run.log \
  --log_every 50 \
  > batch_out/nohup.stdout 2>&1 &
```

监控：

```bash
tail -f batch_out/run.log
```

Step1 会生成诸如：

- `batch_out/plant_conserved.m2_pri.nonstarU_21nt.ami_added.<ami_name>.json`
- `batch_out/plant_conserved.m2_pri.nonstarU_21nt.ami_added.bubblefold.<ami_name>.json`

> 下一步 `bubble_simplified.py` 必须使用 **Step1 产出的带 bubblefold json**，不要用原始输入 JSON。

## Step 2: `bubble_simplified.py` 推理 + 转 dual_ready + 产出 selection

```bash
python bubble_simplified.py \
  --ckpt best_model.pth \
  --input-json batch_out/plant_conserved.m2_pri.nonstarU_21nt.ami_added.NbPDS.1.json \
  --generated-dual-ready-json batch_out/bubblefold.dual_ready.json \
  --batch-size 128 \
  --num-workers 8 \
  --family-topn 3 \
  --global-topk 500 \
  --inference-out batch_out/inference.json \
  --selection-out batch_out/selected.json \
  --require-both-arms
```

### Step2 关键输入输出解释

- `--input-json`：应为 Step1 输出的（包含 `new_pri_seq`、`pri_structure`、`ami_edit`、`bubble_edit`/`mature_seqs` 等信息）JSON。  
- `--generated-dual-ready-json`：由 `input-json` 自动转换得到的中间格式（模型直接读取 `hp_ids/st_ids/start/end/super_id` 等）。
- `inference.json`：逐候选的推理结果（含 `pred/true/top1_prob/true_prob/guide_arm/score/meta`）。
- `selected.json`：按 `family_topn` 与 `global_topk` 筛选后的子集。

### score 的真实定义（按代码）

`score` 来自 `bubble_simplified.py`：

1. 先根据 `ami_edit.ami_seq` 与 `true` 区间切片匹配，判定 guide arm（5p 或 3p）；
2. 若 guide 在 5p：`score = true_prob.s5 * true_prob.e5`；
3. 若 guide 在 3p：`score = true_prob.s3 * true_prob.e3`；
4. 若无法判定 guide arm，则 `score=None`。

---

## Outputs（文件与字段解释）

### 1) gate_then_span 输出

- `gate.tsv`
  - `id`: 序列 ID
  - `length`: 有效长度
  - `probability`: gate 的 sigmoid 概率（pre-miRNA 置信）
  - `logit`: sigmoid 前分数
- `accepted.fasta`: 通过阈值的序列
- `rejected.fasta`: 未通过阈值的序列
- `folded.tsv`（可选）：`id, seq, struct, mfe`

### 2) infer_fasta 输出 JSON（`--out`）

每条记录包含：

- `id`, `length`, `super_id`
- `pri_seq`, `pri_structure`
- `pred`: `s5/e5/s3/e3`（闭区间 index）
- `pred_prob`: 对应位置 softmax 概率
- `pred_seq`: `mature_5p`, `mature_3p`

当提供 `--guide_head_ckpt` 时，还会额外包含：

- `guide_pred`
  - `guide_is_5p_prob`: guide 是 5p 的概率
  - `guide_is_3p_prob`: guide 是 3p 的概率（`1 - guide_is_5p_prob`）
  - `guide_arm`: `"5p"` 或 `"3p"`
  - `star_arm`: 与 `guide_arm` 相对的另一条臂
  - `guide_seq`: 被判定为 guide 的成熟序列（来自 `pred_seq`）
  - `star_seq`: 被判定为 star 的成熟序列（来自 `pred_seq`）

示例（单条记录结构）：

```json
{
  "id": "seq1",
  "length": 112,
  "super_id": 0,
  "pri_seq": "...",
  "pri_structure": "...",
  "pred": { "s5": 12, "e5": 33, "s3": 70, "e3": 91 },
  "pred_prob": { "s5": 0.92, "e5": 0.88, "s3": 0.81, "e3": 0.79 },
  "pred_seq": { "mature_5p": "UGAG...", "mature_3p": "ACCU..." },
  "guide_pred": {
    "guide_is_5p_prob": 0.87,
    "guide_is_3p_prob": 0.13,
    "guide_arm": "5p",
    "star_arm": "3p",
    "guide_seq": "UGAG...",
    "star_seq": "ACCU..."
  }
}
```

### 3) batch_ami_pipeline 输出

每个 ami 生成两类文件：

- `*.ami_added.<ami>.json`：guide 替换后，含 `ami_edit`
- `*.ami_added.bubblefold.<ami>.json`：bubblefold 后，含 `bubble_edit`, `new_pri_seq_bubble`, `bubble_status`

### 4) bubble_simplified 输出

- `inference.json`（list）常见字段：
  - `uid`, `family`, `species`, `header`
  - `pred` / `true`
  - `top1_prob`: 预测 argmax 位置概率
  - `true_prob`: 真值位置概率
  - `guide_arm`: 由 meta 中 `ami_edit.ami_seq` 推断
  - `score`: guide arm 上的 `true_prob(start) * true_prob(end)`
  - `meta`: 附带 `gid/species/ami_seq/amirna_star`
- `selected.json`（dict）
  - `per_family`: 每个 family topN
  - `global_topk`: 全局 topK

---

## CPU fallback 示例

如果没有 GPU：

```bash
python gate_then_span.py \
  --fasta example_111.fa \
  --backbone-ckpt checkpoints/best_model.pth \
  --head-ckpt checkpoints/best_head.pth \
  --outdir gate_cpu \
  --device cpu \
  --threshold 0.5
```

```bash
python bubble_simplified.py \
  --ckpt checkpoints/best_model.pth \
  --input-json batch_out/plant_conserved.m2_pri.nonstarU_21nt.ami_added.bubblefold.NbPDS.1.json \
  --generated-dual-ready-json batch_out/bubblefold.dual_ready.json \
  --device cpu \
  --no-amp \
  --inference-out batch_out/inference.cpu.json \
  --selection-out batch_out/selected.cpu.json
```

---

## Best Practices（权重与 Git）

- 不要把 `.pth` 大文件提交到 Git。
- 建议在 `.gitignore` 中加入：

```gitignore
checkpoints/
checkpoint/
*.pth
*.pt
```

- 权重通过 Release / 网盘托管，README 只说明下载与放置路径。

---

## Troubleshooting / FAQ

### 1) `RNAfold not available` / `Cannot run 'RNAfold'`

- 确认安装 ViennaRNA：`conda install -c bioconda viennarna`
- 确认 `RNAfold --version` 可执行
- `gate_then_span.py` 可用 `--fold-backend python`（需 `import RNA` 成功）

### 2) `backend=python requested but ViennaRNA python module RNA is not available`

你的环境只有 CLI 没有 Python binding。可改为：

```bash
--fold-backend cmd --rnafold-bin RNAfold
```

### 3) `Unexpected head checkpoint format: keys=...`

`gate_then_span.py` 期望 `head-ckpt` 中有至少两个键：

- `head`
- `cfg`

请确认你加载的是 gate 头权重而不是 backbone 权重。

### 4) `No sequence passed gate`

说明所有输入 `probability < threshold`。可尝试：

- 降低 `--threshold`（如 0.3）
- 检查输入是否是 pre-miRNA 前体而非 mature 片段
- 先查看 `gate.tsv` 分布

### 5) `infer_fasta` 输出条目比 FASTA 少

脚本会跳过：

- 空序列
- 长度 `> --max_len`（默认 1022）

可调大 `--max_len` 或先过滤输入。

### 6) `bubble_simplified --input-json` 后结果很少 / `score=None` 很多

常见原因：

- 输入不是 Step1 产出的带 `ami_edit` / `bubble_edit` JSON
- 无法从 `ami_edit.ami_seq` 匹配到 `true` 的 5p/3p 片段，导致 `guide_arm` 判定失败
- `--require-both-arms` 过滤过严

### 7) Windows 下载脚本没有拉到权重

`scripts/download_checkpoints.bat` 依赖：

- `gh` CLI 已登录
- Release 标签存在
- `TAG`/`REPO` 与实际发布一致

必要时手动下载 Release assets 放到 `checkpoints/`。

---


### 8) 我想先检查环境再跑

```bash
python scripts/check_env.py --strict
```

默认会检查：
- `checkpoints/best_model.pth`
- `checkpoints/best_head.pth`
- 示例输入文件
- `torch`/`RNA` 导入与 `RNAfold --version`

可自定义 checkpoint 目录：

```bash
python scripts/check_env.py --checkpoints-dir checkpoints --required best_model.pth best_head.pth --strict
```

---
