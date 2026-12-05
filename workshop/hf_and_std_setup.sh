#!/usr/bin/env bash
# setup.sh — get stable-diffusion.cpp (compile by default, prebuilt optional) and download model weights.
#
# Usage (from anywhere):
#   bash setup.sh                # compile from source (default) + SD-Turbo + TAESD
#   bash setup.sh --prebuilt     # try a prebuilt release first, compile if it fails
#   bash setup.sh --rebuild      # delete the existing build and compile again
#   bash setup.sh --with-flux    # also FLUX.1-schnell GGUF files (~11GB, gated VAE)
#   (flags can be combined)
#
# Env: JOBS=2 bash setup.sh      # override parallel compile jobs
set -euo pipefail

# Always work relative to this script, so paths match server.py's defaults
cd "$(dirname "${BASH_SOURCE[0]}")"

WITH_FLUX=0
PREBUILT=0
REBUILD=0
for arg in "$@"; do
  case "$arg" in
    --with-flux) WITH_FLUX=1 ;;
    --prebuilt)  PREBUILT=1 ;;
    --rebuild)   REBUILD=1 ;;
    *) echo "Unknown option: $arg"; exit 1 ;;
  esac
done

SD_DIR="stable-diffusion.cpp"
SD_BIN="$SD_DIR/build/bin/sd-cli"
MODELS="models"
JOBS="${JOBS:-$(nproc)}"

log() { printf '\n==> %s\n' "$*"; }

# Does this binary actually run on this machine? (catches glibc / missing-lib problems)
sd_works() {
  local out
  out="$("$1" --help 2>&1 || true)"
  grep -qiE "usage|--model|--prompt" <<<"$out"
}

# ---------- 1. prerequisites ----------
log "Checking prerequisites"
for bin in git curl; do
  command -v "$bin" >/dev/null || { echo "Missing '$bin'. Install it (e.g. sudo apt-get install -y git curl)"; exit 1; }
done

if ! command -v hf >/dev/null; then
  log "Installing huggingface_hub (provides the 'hf' CLI)"
  pip install -U huggingface_hub
fi

# ---------- 2a. prebuilt binary (optional) ----------
try_prebuilt() {
  for bin in python3 unzip; do
    command -v "$bin" >/dev/null || { echo "need '$bin' for the prebuilt download"; return 1; }
  done

  local api="https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest"
  local url
  url="$(curl -fsSL "$api" | python3 -c '
import json, sys
bad = ("cuda","cublas","vulkan","rocm","hip","sycl","metal","opencl","musa",
       "win","darwin","macos","android","arm","aarch")
best = None
for a in json.load(sys.stdin).get("assets", []):
    n = a["name"].lower()
    if not n.endswith(".zip") or "linux" not in n: continue
    if not any(k in n for k in ("x86_64","x64","amd64")): continue
    if any(b in n for b in bad): continue
    if "noavx" in n: rank = 4
    elif "avx512" in n: rank = 0
    elif "avx2" in n: rank = 1
    elif "avx" in n: rank = 2
    else: rank = 3
    if best is None or rank < best[0]: best = (rank, a["browser_download_url"])
print(best[1] if best else "")
')" || { echo "could not query GitHub releases"; return 1; }

  [[ -n "$url" ]] || { echo "no matching Linux x86_64 CPU asset found"; return 1; }
  echo "using prebuilt: $url"

  local tmp; tmp="$(mktemp -d)"
  if ! curl -fSL -o "$tmp/sd.zip" "$url" || ! unzip -q "$tmp/sd.zip" -d "$tmp/x"; then
    rm -rf "$tmp"; return 1
  fi

  local found
  found="$(find "$tmp/x" -type f \( -name sd-cli -o -name sd \) | head -n1)"
  if [[ -z "$found" ]]; then rm -rf "$tmp"; echo "no sd/sd-cli inside the zip"; return 1; fi

  mkdir -p "$SD_DIR/build/bin"
  cp -a "$(dirname "$found")"/. "$SD_DIR/build/bin/"      # keep any bundled .so files next to it
  [[ -e "$SD_BIN" ]] || cp "$SD_DIR/build/bin/$(basename "$found")" "$SD_BIN"
  chmod +x "$SD_DIR/build/bin/"* 2>/dev/null || true
  rm -rf "$tmp"

  if sd_works "$SD_BIN"; then
    return 0
  fi
  echo "prebuilt binary doesn't run on this machine"
  rm -rf "$SD_DIR/build"
  return 1
}

# ---------- 2b. compile from source (default) ----------
build_from_source() {
  for bin in cmake g++ make; do
    command -v "$bin" >/dev/null || { echo "Missing '$bin'. Install it (e.g. sudo apt-get install -y build-essential cmake)"; exit 1; }
  done

  if [[ ! -f "$SD_DIR/CMakeLists.txt" ]]; then
    log "Cloning stable-diffusion.cpp"
    rm -rf "$SD_DIR"      # only holds leftovers from a failed prebuilt install
    git clone --recursive --depth 1 --shallow-submodules \
      https://github.com/leejet/stable-diffusion.cpp "$SD_DIR"
  else
    log "stable-diffusion.cpp already cloned (skipping clone)"
  fi

  local gen=() launcher=()
  # Only pick a generator for a fresh build dir; changing it on an existing one makes cmake fail
  if [[ ! -f "$SD_DIR/build/CMakeCache.txt" ]] && command -v ninja >/dev/null; then
    gen=(-G Ninja)
  fi
  command -v ccache >/dev/null && launcher=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)

  log "Compiling sd-cli with $JOBS jobs (10-25 min on 2 physical cores)"
  cmake -S "$SD_DIR" -B "$SD_DIR/build" -DCMAKE_BUILD_TYPE=Release "${gen[@]}" "${launcher[@]}"
  cmake --build "$SD_DIR/build" --config Release -j"$JOBS" --target sd-cli
}

# ---------- 2c. choose ----------
if [[ "$REBUILD" == 1 ]]; then
  log "Removing existing build (--rebuild)"
  rm -rf "$SD_DIR/build"
fi

if [[ -x "$SD_BIN" ]] && sd_works "$SD_BIN"; then
  log "sd-cli already present and working (skipping; use --rebuild to recompile)"
elif [[ "$PREBUILT" == 1 ]]; then
  log "Trying prebuilt stable-diffusion.cpp release"
  if try_prebuilt; then
    log "Prebuilt binary is working"
  else
    log "Prebuilt unavailable, falling back to compiling"
    build_from_source
  fi
else
  build_from_source
fi

if ! sd_works "$SD_BIN"; then
  echo "sd-cli is missing or doesn't run. Check: ls $SD_DIR/build/bin"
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