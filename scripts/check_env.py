#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
check_env.py

自动校验运行环境与 checkpoint 文件存在性：
- 必需文件（默认 best_model.pth / best_head_qua.pth / best_head_guide.pth）
- 常用输入样例文件（可选）
- 可选依赖探测（torch / RNA / RNAfold）

用法示例：
  python scripts/check_env.py
  python scripts/check_env.py --checkpoints-dir checkpoints --required best_model.pth best_head_qua.pth best_head_guide.pth
  python scripts/check_env.py --strict
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def check_file(path: Path, label: str) -> CheckResult:
    if path.exists() and path.is_file():
        return CheckResult(label, True, f"FOUND: {path}")
    return CheckResult(label, False, f"MISSING: {path}")


def check_import(mod: str) -> CheckResult:
    try:
        importlib.import_module(mod)
        return CheckResult(f"python import {mod}", True, "OK")
    except Exception as e:
        return CheckResult(f"python import {mod}", False, str(e))


def check_cmd(cmd: List[str], label: str) -> CheckResult:
    exe = cmd[0]
    if shutil.which(exe) is None:
        return CheckResult(label, False, f"command not found: {exe}")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if p.returncode == 0:
            line = (p.stdout.strip() or p.stderr.strip()).splitlines()[:1]
            msg = line[0] if line else "OK"
            return CheckResult(label, True, msg)
        return CheckResult(label, False, f"exit={p.returncode} stderr={p.stderr.strip()[:200]}")
    except Exception as e:
        return CheckResult(label, False, str(e))


def print_result(r: CheckResult) -> None:
    icon = "✅" if r.ok else "❌"
    print(f"{icon} {r.name}: {r.detail}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Check miRstring env & checkpoint files")
    ap.add_argument("--checkpoints-dir", default="checkpoints", help="checkpoint directory")
    ap.add_argument(
        "--required",
        nargs="+",
        default=["best_model.pth", "best_head_qua.pth", "best_head_guide.pth"],
        help="required checkpoint filenames under --checkpoints-dir",
    )
    ap.add_argument(
        "--sample-files",
        nargs="*",
        default=["example_111.fa", "example_ami7.txt", "viridiplantae_scaffold.json", "metazoa_scaffold.json"],
        help="optional sample input files to verify",
    )
    ap.add_argument("--skip-runtime", action="store_true", help="skip runtime dependency checks")
    ap.add_argument("--strict", action="store_true", help="non-zero exit if any check fails")
    args = ap.parse_args()

    results: List[CheckResult] = []

    ckpt_dir = Path(args.checkpoints_dir)
    for fn in args.required:
        results.append(check_file(ckpt_dir / fn, f"checkpoint {fn}"))

    for sf in args.sample_files:
        results.append(check_file(Path(sf), f"sample file {sf}"))

    if not args.skip_runtime:
        results.append(check_import("torch"))
        results.append(check_import("numpy"))
        results.append(check_import("tqdm"))
        results.append(check_import("RNA"))
        results.append(check_cmd(["RNAfold", "--version"], "RNAfold --version"))

    print("=== miRstring environment check ===")
    for r in results:
        print_result(r)

    fail_count = sum(1 for r in results if not r.ok)
    print(f"\nSummary: total={len(results)} fail={fail_count}")

    if args.strict and fail_count > 0:
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
