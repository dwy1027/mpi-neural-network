#!/usr/bin/env bash
# Download the UCI Optical Recognition of Handwritten Digits original 32x32
# bitmaps and convert them to the headerless format expected by this program.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/coursework/datasets"
BASE_URL="https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$DEST"

download() {
    local name="$1"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$BASE_URL/$name" -o "$TMP/$name"
    elif command -v wget >/dev/null 2>&1; then
        wget -q "$BASE_URL/$name" -O "$TMP/$name"
    else
        echo "Need curl or wget to download $name" >&2
        exit 1
    fi
}

decompress() {
    local src="$1"
    local dst="$2"
    if command -v gzip >/dev/null 2>&1 && gzip -dc "$src" > "$dst" 2>/dev/null; then
        return 0
    fi
    if command -v uncompress >/dev/null 2>&1; then
        uncompress -c "$src" > "$dst"
        return 0
    fi
    echo "Need gzip or uncompress to unpack $src" >&2
    exit 1
}

convert() {
    local src="$1"
    local dst="$2"
    local expected="$3"
    python3 - "$src" "$dst" "$expected" <<'PY'
import sys
from pathlib import Path

src, dst, expected = sys.argv[1], sys.argv[2], int(sys.argv[3])
lines = Path(src).read_text().splitlines()
i = 0
while i < len(lines) and not (len(lines[i]) == 32 and set(lines[i]) <= {"0", "1"}):
    i += 1
body = lines[i:]
labels = [line for line in body if line.strip().isdigit() and len(line.strip()) <= 2]
if len(labels) != expected:
    raise SystemExit(f"{dst}: expected {expected} labels, found {len(labels)}")
Path(dst).write_text("\n".join(body) + "\n")
print(f"Wrote {dst} ({expected} patterns)")
PY
}

download optdigits-orig.tra.Z
download optdigits-orig.cv.Z
decompress "$TMP/optdigits-orig.tra.Z" "$TMP/optdigits-orig.tra"
decompress "$TMP/optdigits-orig.cv.Z" "$TMP/optdigits-orig.cv"
convert "$TMP/optdigits-orig.tra" "$DEST/optdigits.tra" 1934
convert "$TMP/optdigits-orig.cv" "$DEST/optdigits.cv" 946
