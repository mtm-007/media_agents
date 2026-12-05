#!/usr/bin/env bash
# setup.sh — build stable-diffusion.cpp and download model weights.
#
# Usage (from anywhere):
#   bash setup.sh              # SD-Turbo + TAESD (what server.py uses now)
#   bash setup.sh --with-flux  # also FLUX.1-schnell GGUF files (~11GB, gated VAE)
set -euo pipefail

# Always work relative to this script, so paths match server.py's defaults
cd "$(dirname "${BASH_SOURCE[0]}")"

WITH_FLUX=0
[[ "${1:-}" == "--with-flux" ]] && WITH_FLUX=1

SD_DIR="stable-diffusion.cpp"
MODELS="models"
JOBS="$(nproc)"

log() { printf '\n==> %s\n' "$*"; }

# ---------- 1. prerequisites ----------
log "Checking prerequisites"
for bin in git cmake g++ make; do
  command -v "$bin" >/dev/null || { echo "Missing '$bin'. Install it (e.g. sudo apt-get install -y build-essential cmake git)"; exit 1; }
done

if ! command -v hf >/dev/null; then
  log "Installing huggingface_hub (provides the 'hf' CLI)"
  pip install -U huggingface_hub
fi

# ---------- 2. stable-diffusion.cpp ----------
if [[ ! -d "$SD_DIR" ]]; then
  log "Cloning stable-diffusion.cpp"
  git clone --recursive https://github.com/leejet/stable-diffusion.cpp "$SD_DIR"
else
  log "stable-diffusion.cpp already cloned (skipping)"
fi

if [[ ! -x "$SD_DIR/build/bin/sd-cli" ]]; then
  log "Building (this takes a few minutes)"
  cmake -S "$SD_DIR" -B "$SD_DIR/build"
  cmake --build "$SD_DIR/build" --config Release -j"$JOBS"
else
  log "sd-cli already built (skipping; delete $SD_DIR/build to rebuild)"
fi

if [[ ! -x "$SD_DIR/build/bin/sd-cli" ]]; then
  echo "Build finished but sd-cli is missing. Check: ls $SD_DIR/build/bin"
  echo "Older versions name it 'sd'; if so run the server with SD_BIN=./$SD_DIR/build/bin/sd"
  exit 1
fi

# ---------- 3. models ----------
mkdir -p "$MODELS/taesd"

# fetch <repo> <file-in-repo> <dest-dir> <expected-path>
fetch() {
  local repo="$1" file="$2" dest="$3" expected="$4"
  if [[ -s "$expected" ]]; then
    echo "have $expected (skipping)"
  else
    echo "downloading $repo/$file"
    hf download "$repo" "$file" --local-dir "$dest"
  fi
}

log "Downloading SD-Turbo + TAESD"
fetch stabilityai/sd-turbo sd_turbo.safetensors "$MODELS" "$MODELS/sd_turbo.safetensors"
fetch madebyollin/taesd diffusion_pytorch_model.safetensors "$MODELS/taesd" "$MODELS/taesd/diffusion_pytorch_model.safetensors"

if [[ "$WITH_FLUX" == 1 ]]; then
  log "Downloading FLUX.1-schnell GGUF set"
  fetch city96/FLUX.1-schnell-gguf flux1-schnell-Q4_K_S.gguf "$MODELS" "$MODELS/flux1-schnell-Q4_K_S.gguf"
  fetch city96/t5-v1_1-xxl-encoder-gguf t5-v1_1-xxl-encoder-Q4_K_M.gguf "$MODELS" "$MODELS/t5-v1_1-xxl-encoder-Q4_K_M.gguf"
  fetch comfyanonymous/flux_text_encoders clip_l.safetensors "$MODELS" "$MODELS/clip_l.safetensors"
  echo "ae.safetensors comes from a gated repo: accept the license on the"
  echo "black-forest-labs/FLUX.1-schnell page and run 'hf auth login' first."
  fetch black-forest-labs/FLUX.1-schnell ae.safetensors "$MODELS" "$MODELS/ae.safetensors"
fi

# ---------- 4. summary ----------
log "Done. Contents:"
ls -lh "$MODELS" "$MODELS/taesd" | grep -v '^total'
cat <<'EOF'

Start the server:
  pip install fastapi uvicorn
  uvicorn server:app --port 8000 --reload
EOF