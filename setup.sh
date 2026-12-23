#!/usr/bin/env bash
# Installs everything into this folder: two Python environments and a pinned Seed-VC checkout.
# Models (several GB) download on first use from Hugging Face and GitHub.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3.11}"
command -v "$PY" >/dev/null || { echo "Python 3.11 is required (set PYTHON=/path/to/python3.11)"; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg is required (macOS: brew install ffmpeg)"; exit 1; }
SEED_VC_COMMIT=51383efd921027683c89e5348211d93ff12ac2a8

if [ ! -d third_party/seed-vc/.git ]; then
  git clone https://github.com/Plachtaa/seed-vc.git third_party/seed-vc
  git -C third_party/seed-vc checkout -q "$SEED_VC_COMMIT"
  git -C third_party/seed-vc apply "$PWD/patches/seed-vc-apple-silicon.patch"
fi

# separation and conversion need conflicting library versions, so each gets its own environment
[ -d .venv-sep ] || "$PY" -m venv .venv-sep
.venv-sep/bin/pip install -q --upgrade pip
.venv-sep/bin/pip install -q "audio-separator[cpu]==0.49.1"

[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements-convert.txt
.venv/bin/pip install -q -e . --no-deps
echo
echo "Ready. Try:  .venv/bin/singvoice song.mp3 --voice me.wav --preview 45"
