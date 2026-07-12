#!/usr/bin/env bash
set -euo pipefail

# download_checkpoints.sh
# Linux/macOS checkpoint downloader.
#
# Defaults can be overridden by env vars:
#   REPO=owner/repo TAG=v1.0.0 OUT_DIR=checkpoints ./scripts/download_checkpoints.sh

REPO="${REPO:-ppksjjtu/miRstring}"
TAG="${TAG:-v1.0.0}"
OUT_DIR="${OUT_DIR:-checkpoints}"
EXTRACT_DIR="${EXTRACT_DIR:-.}"

mkdir -p "$OUT_DIR"

echo "[INFO] repo=$REPO tag=$TAG out_dir=$OUT_DIR"

have_cmd() { command -v "$1" >/dev/null 2>&1; }

download_with_gh() {
  echo "[INFO] Downloading release assets with gh..."
  gh release download "$TAG" -R "$REPO" -D "$OUT_DIR"
}

download_with_curl() {
  if ! have_cmd curl; then
    echo "[ERROR] Neither gh nor curl available. Install GitHub CLI (gh) or curl." >&2
    return 1
  fi

  local api="https://api.github.com/repos/${REPO}/releases/tags/${TAG}"
  local auth_header=()

  if [[ -n "${GITHUB_TOKEN:-}" ]]; then
    auth_header=(-H "Authorization: Bearer ${GITHUB_TOKEN}")
  fi

  echo "[INFO] Query release metadata via GitHub API..."
  local json
  json=$(curl -fsSL "${auth_header[@]}" "$api")

  local urls
  urls=$(printf '%s' "$json" | python - <<'PY'
import json,sys
obj=json.load(sys.stdin)
for a in obj.get("assets", []):
    u=a.get("browser_download_url")
    if u:
        print(u)
PY
)

  if [[ -z "$urls" ]]; then
    echo "[ERROR] No assets found for ${REPO}@${TAG}" >&2
    return 1
  fi

  echo "[INFO] Downloading assets with curl..."
  while IFS= read -r url; do
    [[ -z "$url" ]] && continue
    fn="$(basename "$url")"
    echo "  - $fn"
    curl -fL "${auth_header[@]}" -o "$OUT_DIR/$fn" "$url"
  done <<< "$urls"
}

extract_archives() {
  echo "[INFO] Extracting archive assets (zip/tar/tar.gz/tgz)..."
  shopt -s nullglob
  local f
  local found=0
  for f in "$OUT_DIR"/*; do
    case "$f" in
      *.zip)
        found=1
        if have_cmd unzip; then
          unzip -o "$f" -d "$EXTRACT_DIR" >/dev/null
        else
          echo "[WARN] unzip not found; skip $f"
        fi
        ;;
      *.tar)
        found=1
        tar -xf "$f" -C "$EXTRACT_DIR"
        ;;
      *.tar.gz|*.tgz)
        found=1
        tar -xzf "$f" -C "$EXTRACT_DIR"
        ;;
    esac
  done
  if [[ $found -eq 0 ]]; then
    echo "[INFO] No archives found; keeping downloaded files as-is."
  fi
}

if have_cmd gh; then
  download_with_gh
else
  echo "[WARN] gh not found. Falling back to curl + GitHub API."
  download_with_curl
fi

extract_archives

echo "[DONE] Download complete."
echo "[INFO] Files in $OUT_DIR:"
ls -1 "$OUT_DIR" || true
