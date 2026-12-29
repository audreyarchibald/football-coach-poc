#!/usr/bin/env bash
# Pack a release binary with the bundled COCO model, the MIT license, and a
# short note about runtime libraries. Does not include models/football.onnx.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:-$ROOT/target/release/football-coach-poc}"
OUT_DIR="${2:-$ROOT/dist}"

if [[ ! -x "$BIN" && ! -f "$BIN" ]]; then
  echo "Release binary not found: $BIN" >&2
  echo "Build it with: cargo build --release --locked" >&2
  exit 1
fi

os="$(uname -s | tr '[:upper:]' '[:lower:]')"
arch="$(uname -m)"
name="football-coach-poc-${os}-${arch}"
stage="$OUT_DIR/$name"

rm -rf "$stage"
mkdir -p "$stage/models" "$OUT_DIR"

cp "$BIN" "$stage/football-coach-poc"
chmod +x "$stage/football-coach-poc"
cp "$ROOT/models/yolov8n.onnx" "$stage/models/yolov8n.onnx"
cp "$ROOT/LICENSE" "$stage/LICENSE"

# ort copies the ONNX Runtime library next to the binary on some platforms.
shopt -s nullglob
for lib in "$(dirname "$BIN")"/libonnxruntime* "$(dirname "$BIN")"/*onnxruntime*; do
  cp "$lib" "$stage/"
done
shopt -u nullglob

cat > "$stage/README.txt" <<EOF
Football Coach PoC
==================

This archive contains the desktop binary and the bundled COCO detector
(models/yolov8n.onnx). The Rust application is MIT; see LICENSE.
models/yolov8n.onnx is AGPL-3.0, not MIT. See the Model license section of
the project README.

Run from this directory:

  ./football-coach-poc

The football detector is not in this archive. After you unpack, you can
create models/football.onnx with scripts/fetch_football_model.py from the
source repository. Auto mode uses that file when it is present.

Runtime libraries
-----------------
The binary links against FFmpeg shared libraries. It does not bundle FFmpeg.

Ubuntu: install the FFmpeg 6 runtime packages from the same Ubuntu release
the GitHub ubuntu-latest runner used (currently 24.04):

  sudo apt install -y libavcodec60 libavdevice60 libavfilter9 libavformat60 \\
    libavutil58 libswresample4 libswscale7 libgtk-3-0t64 libxkbcommon0 \\
    libxkbcommon-x11-0

If those package names are missing, install the FFmpeg runtime libraries
that match the machine that built the binary. A binary built against
FFmpeg 6 will not start against a different soname.

macOS: install FFmpeg 8 and keep it on the library search path:

  brew install ffmpeg@8
  export DYLD_LIBRARY_PATH="\$(brew --prefix ffmpeg@8)/lib\${DYLD_LIBRARY_PATH:+:\$DYLD_LIBRARY_PATH}"

The GitHub macOS runner is Apple Silicon. This archive is whatever
architecture that runner reported ($(uname -s) $(uname -m) when packed).
Intel Mac and Windows binaries are not produced by the release workflow.

yt-dlp is only needed to load a URL. Live Watch is macOS-only.
EOF

archive="$OUT_DIR/${name}.tar.gz"
tar -C "$OUT_DIR" -czf "$archive" "$name"
echo "$archive"
