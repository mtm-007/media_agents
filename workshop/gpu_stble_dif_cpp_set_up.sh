#!/usr/bin/env bash
# setup.sh — build stable-diffusion.cpp into separate CPU and CUDA folders, download models.
#
#   stable-diffusion.cpp/build-cpu/    CPU binary
#   stable-diffusion.cpp/build-cuda/   CUDA binary (for the GPU(s) you choose)
#
# Default: builds BOTH (CPU first, then CUDA), even if this machine has no GPU.
# The CUDA build only needs nvcc (CUDA toolkit), not a GPU or driver.
# The newest nvcc found (PATH or /usr/local/cuda-*) is used; 12.4+ is recommended.
#
# Usage:
#   bash setup.sh                       # CPU + CUDA (default targets: t4,l4 if no local GPU)
#   bash setup.sh --cpu                 # CPU binary only
#   bash setup.sh --cuda                # CUDA binary only (error if nvcc is missing)
#   DEFAULT_GPUS=t4 bash setup.sh       # CUDA for T4 only (when no local GPU)
#   GPUS=t4,l4,h100 bash setup.sh       # CUDA for exactly these GPUs (also --for-gpu=...)
#   bash setup.sh --prebuilt            # CPU only: try a prebuilt release first
#   bash setup.sh --rebuild             # rebuild ONLY the backend(s) selected this run
#   bash setup.sh --no-models           # build only, skip downloads
#   bash setup.sh --with-flux           # also FLUX.1-schnell GGUF files (~11GB, gated VAE)
#
# GPU names: v100 t4 a100 a10 a10g a40 l4 l40 l40s h100 h200 b200, or raw numbers (75, 89, ...)
# Env: JOBS=2  GPUS="t4,l4"  DEFAULT_GPUS="t4,l4"  CUDA_ARCHS="75"  EXTRA_ARCHS="89"
#      SD_REF=<tag|commit>   pin the stable-diffusion.cpp source (applies on a fresh clone)
#      CUDAHOSTCXX=/usr/bin/g++-12   force a CUDA host compiler
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
SELF="$(pwd)/$(basename "${BASH_SOURCE[0]}")"

GPUS="${GPUS:-}"
WITH_FLUX=0; PREBUILT=0; REBUILD=0; NO_MODELS=0; BOTH=0; MODE=auto
for arg in "$@"; do
  case "$arg" in
    --with-flux) WITH_FLUX=1 ;;
    --prebuilt)  PREBUILT=1 ;;
    --rebuild)   REBUILD=1 ;;
    --no-models) NO_MODELS=1 ;;
    --both)      BOTH=1 ;;
    --cpu)       MODE=cpu ;;
    --cuda)      MODE=cuda ;;
    --for-gpu=*) GPUS="${arg#--for-gpu=}" ;;
    *) echo "Unknown option: $arg"; exit 1 ;;
  esac
done

# Default: build CPU and CUDA. --cpu or --cuda select just one.
[[ "$MODE" == auto ]] && BOTH=1

SD_DIR="stable-diffusion.cpp"
MODELS="models"
JOBS="${JOBS:-$(nproc)}"

log() { printf '\n==> %s\n' "$*"; }

# --both: run a CPU-only pass first (child process), then continue below as the CUDA pass
if [[ "$BOTH" == 1 ]]; then
  child=(--cpu --no-models)
  [[ "$REBUILD" == 1 ]] && child+=(--rebuild)
  [[ "$PREBUILT" == 1 ]] && child+=(--prebuilt)
  log "Pass 1/2: CPU build"
  bash "$SELF" "${child[@]}"
  log "Pass 2/2: CUDA build"
fi

HAS_DRIVER=0
if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then HAS_DRIVER=1; fi

# A CUDA binary can't start without the NVIDIA driver, so on a GPU-less box
# accept it if it is executable and its stamp says CUDA.
sd_works() {
  local out
  out="$("$1" --help 2>&1 || true)"
  if grep -qiE "usage|--model|--prompt" <<<"$out"; then return 0; fi
  [[ "$HAS_DRIVER" == 0 && -x "$1" && "$(cat "$STAMP" 2>/dev/null)" == cuda:* ]]
}

# t4,l4 or 75,89  ->  75;89
resolve_archs() {
  local out=() x
  for x in ${1//,/ }; do
    case "${x,,}" in
      v100) out+=(70) ;;
      t4) out+=(75) ;;
      a100|a30) out+=(80) ;;
      a10|a10g|a40|a16) out+=(86) ;;
      l4|l40|l40s) out+=(89) ;;
      h100|h200|h800|gh200) out+=(90) ;;
      b200|b100) out+=(100) ;;
      rtx50*|5090|5080) out+=(120) ;;
      [0-9]*) out+=("$x") ;;
      *) echo "Unknown GPU '$x'. Use a name (t4, l4, a100, h100...) or a number like 75." >&2; exit 1 ;;
    esac
  done
  printf '%s\n' "${out[@]}" | sort -un | paste -sd';' -
}

arch_from_name() {
  case "$1" in
    *V100*) echo 70 ;;  *T4*) echo 75 ;;  *A100*|*A30*) echo 80 ;;
    *A10*|*A40*|*A16*|*"RTX 30"*|*"RTX A"*) echo 86 ;;
    *L40*|*L4*|*"RTX 40"*|*Ada*) echo 89 ;;
    *H100*|*H200*|*H800*|*GH200*) echo 90 ;;
    *B200*|*B100*|*GB200*) echo 100 ;;
    *"RTX 50"*) echo 120 ;;
    *) echo "" ;;
  esac
}

# Find the NEWEST nvcc (PATH or /usr/local/cuda-*), pin it, and put it first on PATH.
NVCC=""; NVCC_VER=0
nvcc_ver() {   # prints 1206 for "release 12.6"
  "$1" --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1 \2/p' \
    | { read -r a b || true; echo $(( ${a:-0} * 100 + ${b:-0} )); }
}
find_nvcc() {
  local c v
  for c in /usr/local/cuda-*/bin/nvcc /usr/local/cuda/bin/nvcc "$(command -v nvcc 2>/dev/null || true)"; do
    [[ -n "$c" && -x "$c" ]] || continue
    v="$(nvcc_ver "$c")"
    if (( v > NVCC_VER )); then NVCC="$c"; NVCC_VER="$v"; fi
  done
  [[ -n "$NVCC" ]] || return 1
  export PATH="$(dirname "$NVCC"):$PATH" CUDACXX="$NVCC"
  if (( NVCC_VER < 1204 )); then
    echo "Warning: nvcc $((NVCC_VER/100)).$((NVCC_VER%100)) is old; recent stable-diffusion.cpp may fail to compile (bf16.cu)." >&2
    echo "         Install CUDA 12.6 (cuda-toolkit-12-6 from NVIDIA's apt repo) and re-run." >&2
  fi
  return 0
}

# ---------- 0. choose backend ----------
BACKEND=cpu; ARCHS=""; GPU_DESC=""

detect_backend() {
  [[ "$MODE" == cpu ]] && return 0

  if [[ -n "$GPUS" ]]; then
    # Explicit target: no local GPU needed, only the CUDA toolkit
    find_nvcc || { echo "Building for GPUS=$GPUS needs nvcc (CUDA toolkit) on this machine. A GPU is not required."; exit 1; }
    ARCHS="$(resolve_archs "$GPUS")"
    GPU_DESC="chosen target: $GPUS"

  elif [[ "$HAS_DRIVER" == 0 ]]; then
    # No local GPU: cross-build for default targets if the toolkit is here
    if ! find_nvcc; then
      echo "nvcc (CUDA toolkit) not found: skipping the CUDA binary."
      [[ "$MODE" == cuda ]] && exit 1
      return 0
    fi
    ARCHS="$(resolve_archs "${DEFAULT_GPUS:-t4,l4}")"
    GPU_DESC="no local GPU; default targets ${DEFAULT_GPUS:-t4,l4}"

  else
    # Local GPU: detect its architecture
    local name cap arch archs=()
    if nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader >/dev/null 2>&1; then
      while IFS=, read -r name cap; do
        name="$(xargs <<<"$name")"; cap="$(xargs <<<"$cap")"
        GPU_DESC+="$name (cc $cap); "; archs+=("${cap//./}")
      done < <(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader)
    else
      while IFS= read -r name; do
        arch="$(arch_from_name "$name")"
        GPU_DESC+="$name (cc ${arch:-unknown}); "
        [[ -n "$arch" ]] && archs+=("$arch")
      done < <(nvidia-smi --query-gpu=name --format=csv,noheader)
    fi
    ARCHS="$(printf '%s\n' "${archs[@]}" | sort -un | paste -sd';' -)"
    if ! find_nvcc; then
      echo "GPU detected (${GPU_DESC}) but nvcc (CUDA toolkit) is missing."
      [[ "$MODE" == cuda ]] && exit 1
      echo "Skipping the CUDA binary."; ARCHS=""; return 0
    fi
  fi

  # Overrides apply in every case above
  [[ -n "${CUDA_ARCHS:-}" ]] && ARCHS="$CUDA_ARCHS"
  if [[ -n "${EXTRA_ARCHS:-}" ]]; then
    ARCHS="$(printf '%s\n' ${ARCHS//;/ } ${EXTRA_ARCHS//;/ } | sort -un | paste -sd';' -)"
  fi
  if [[ -z "$ARCHS" ]]; then
    echo "Couldn't work out the GPU architecture; set GPUS=t4 (for example) or CUDA_ARCHS=75"
    [[ "$MODE" == cuda ]] && exit 1
    return 0
  fi
  BACKEND=cuda
}

# Older layouts used a single build/ folder: move it to the matching new name
migrate_legacy() {
  local old="$SD_DIR/build" stamp dest
  [[ -d "$old" ]] || return 0
  stamp="$(cat "$old/.backend" 2>/dev/null || echo cpu)"
  dest="$SD_DIR/build-cpu"; [[ "$stamp" == cuda:* ]] && dest="$SD_DIR/build-cuda"
  if [[ -e "$dest" ]]; then echo "Legacy $old left in place ($dest already exists)"; return 0; fi
  log "Moving legacy $old -> $dest"
  mv "$old" "$dest"
}

log "Choosing backend"
migrate_legacy
detect_backend
if [[ "$BACKEND" == cuda ]]; then
  echo "GPU: ${GPU_DESC:-n/a}"
  echo "nvcc: $NVCC (release $((NVCC_VER/100)).$((NVCC_VER%100)))"
  echo "Build target: CUDA, architectures: $ARCHS"
  WANT="cuda:$ARCHS"
  BUILD_DIR="$SD_DIR/build-cuda"
else
  echo "Building for CPU"
  WANT="cpu"
  BUILD_DIR="$SD_DIR/build-cpu"
fi
SD_BIN="$BUILD_DIR/bin/sd-cli"
STAMP="$BUILD_DIR/.backend"

# Does the existing build ($1) cover what's wanted ($2)?
covers() {
  [[ "$1" == "$2" ]] && return 0
  [[ "$1" == cuda:* && "$2" == cuda:* ]] || return 1
  local a w="${2#cuda:}"
  for a in ${w//;/ }; do [[ ";${1#cuda:};" == *";$a;"* ]] || return 1; done
}

# ---------- 1. prerequisites ----------
log "Checking prerequisites"
for bin in git curl; do
  command -v "$bin" >/dev/null || { echo "Missing '$bin'. Install it (e.g. sudo apt-get install -y git curl)"; exit 1; }
done
if [[ "$NO_MODELS" == 0 ]] && ! command -v hf >/dev/null; then
  log "Installing huggingface_hub (provides the 'hf' CLI)"
  pip install -U huggingface_hub
fi

# ---------- 2a. prebuilt binary (CPU only) ----------
try_prebuilt() {
  for bin in python3 unzip; do
    command -v "$bin" >/dev/null || { echo "need '$bin' for the prebuilt download"; return 1; }
  done
  local api="https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest" url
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

  local tmp found; tmp="$(mktemp -d)"
  if ! curl -fSL -o "$tmp/sd.zip" "$url" || ! unzip -q "$tmp/sd.zip" -d "$tmp/x"; then
    rm -rf "$tmp"; return 1
  fi
  found="$(find "$tmp/x" -type f \( -name sd-cli -o -name sd \) | head -n1)"
  if [[ -z "$found" ]]; then rm -rf "$tmp"; echo "no sd/sd-cli inside the zip"; return 1; fi
  mkdir -p "$BUILD_DIR/bin"
  cp -a "$(dirname "$found")"/. "$BUILD_DIR/bin/"
  [[ -e "$SD_BIN" ]] || cp "$BUILD_DIR/bin/$(basename "$found")" "$SD_BIN"
  chmod +x "$BUILD_DIR/bin/"* 2>/dev/null || true
  rm -rf "$tmp"
  if sd_works "$SD_BIN"; then return 0; fi
  echo "prebuilt binary doesn't run on this machine"
  rm -rf "$BUILD_DIR"
  return 1
}

# ---------- 2b. compile from source ----------
build_from_source() {
  for bin in cmake g++ make; do
    command -v "$bin" >/dev/null || { echo "Missing '$bin'. Install it (e.g. sudo apt-get install -y build-essential cmake)"; exit 1; }
  done
  if [[ ! -f "$SD_DIR/CMakeLists.txt" ]]; then
    log "Cloning stable-diffusion.cpp${SD_REF:+ (pinned to $SD_REF)}"
    rm -rf "$SD_DIR"
    if [[ -n "${SD_REF:-}" ]]; then
      # a pinned ref needs full history
      git clone --recursive https://github.com/leejet/stable-diffusion.cpp "$SD_DIR"
      git -C "$SD_DIR" checkout "$SD_REF"
      git -C "$SD_DIR" submodule update --init --recursive
    else
      git clone --recursive --depth 1 --shallow-submodules \
        https://github.com/leejet/stable-diffusion.cpp "$SD_DIR"
    fi
  else
    log "stable-diffusion.cpp already cloned (skipping clone)"
  fi

  local gen=() launcher=() backend_flags=()

  if [[ "$BACKEND" == cuda ]]; then
    local opt   # option name differs between versions: read it from this checkout
    if   grep -q 'SD_CUDA'   "$SD_DIR/CMakeLists.txt"; then opt=SD_CUDA
    elif grep -q 'SD_CUBLAS' "$SD_DIR/CMakeLists.txt"; then opt=SD_CUBLAS
    else echo "Can't find a CUDA option in $SD_DIR/CMakeLists.txt; check the README build section"; exit 1; fi
    backend_flags=("-D${opt}=ON" "-DCMAKE_CUDA_ARCHITECTURES=$ARCHS" "-DCMAKE_CUDA_COMPILER=$NVCC")

    # nvcc older than 12.4 rejects GCC 13+: use g++-12 as the CUDA host compiler if available
    local gcc_major; gcc_major="$(gcc -dumpversion | cut -d. -f1)"
    if (( NVCC_VER < 1204 )) && [[ -z "${CUDAHOSTCXX:-}" && "$gcc_major" -gt 12 ]]; then
      if command -v g++-12 >/dev/null; then
        export CUDAHOSTCXX="$(command -v g++-12)"
        echo "GCC $gcc_major is too new for this nvcc; using CUDAHOSTCXX=$CUDAHOSTCXX"
      else
        echo "Warning: GCC $gcc_major may be rejected by this nvcc. If the build fails, run:"
        echo "  sudo apt-get install -y gcc-12 g++-12"
      fi
    fi
    [[ -n "${CUDAHOSTCXX:-}" ]] && backend_flags+=("-DCMAKE_CUDA_HOST_COMPILER=$CUDAHOSTCXX")

    # A leftover build dir caches the compiler it was configured with: drop it if that differs
    if [[ -f "$BUILD_DIR/CMakeCache.txt" ]] && ! grep -q "^CMAKE_CUDA_COMPILER:.*=$NVCC\$" "$BUILD_DIR/CMakeCache.txt"; then
      echo "Stale CUDA build dir (configured with a different nvcc): removing $BUILD_DIR"
      rm -rf "$BUILD_DIR"
    fi

    log "Compiling sd-cli with CUDA ($opt), nvcc $((NVCC_VER/100)).$((NVCC_VER%100)), architectures $ARCHS, $JOBS jobs -> $BUILD_DIR"
  else
    log "Compiling sd-cli for CPU with $JOBS jobs -> $BUILD_DIR (10-25 min on 2 physical cores)"
  fi

  # Pick a generator only for a fresh build dir (changing it on an existing one makes cmake fail)
  if [[ ! -f "$BUILD_DIR/CMakeCache.txt" ]] && command -v ninja >/dev/null; then gen=(-G Ninja); fi
  command -v ccache >/dev/null && launcher=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)

  if ! cmake -S "$SD_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
       "${gen[@]}" "${launcher[@]}" "${backend_flags[@]}"; then
    rm -rf "$BUILD_DIR"   # don't leave a bad configure (and its cached compiler) behind
    echo "cmake configure failed; removed $BUILD_DIR so the next run starts clean."
    exit 1
  fi
  if ! cmake --build "$BUILD_DIR" --config Release -j"$JOBS" --target sd-cli; then
    echo "Build failed. Look for the first line containing 'error:' above (not the final gmake lines)."
    echo "$BUILD_DIR is kept for an incremental retry; use --rebuild for a clean start."
    exit 1
  fi

  # Record what produced this binary, so it can be reproduced after a re-clone
  {
    echo "commit: $(git -C "$SD_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    [[ "$BACKEND" == cuda ]] && echo "nvcc: $((NVCC_VER/100)).$((NVCC_VER%100))"
  } > "$BUILD_DIR/.commit"
}

# ---------- 2c. choose ----------
if [[ "$REBUILD" == 1 ]]; then
  log "Removing $BUILD_DIR (--rebuild); the other backend's folder is untouched"
  rm -rf "$BUILD_DIR"
fi

HAVE="none"
if [[ -x "$SD_BIN" ]] && sd_works "$SD_BIN"; then
  HAVE="$(cat "$STAMP" 2>/dev/null || echo cpu)"
fi

if covers "$HAVE" "$WANT"; then
  log "$BUILD_DIR already built for '$HAVE' (covers '$WANT'); skipping. Use --rebuild to recompile."
else
  if [[ "$HAVE" != none ]]; then
    log "Existing $BUILD_DIR is '$HAVE' but '$WANT' is needed: rebuilding it"
    rm -rf "$BUILD_DIR"
  fi
  if [[ "$PREBUILT" == 1 && "$BACKEND" == cpu ]]; then
    log "Trying prebuilt stable-diffusion.cpp release"
    if try_prebuilt; then log "Prebuilt binary is working"
    else log "Prebuilt unavailable, falling back to compiling"; build_from_source; fi
  else
    [[ "$PREBUILT" == 1 ]] && echo "(--prebuilt is CPU-only; compiling for CUDA instead)"
    build_from_source
  fi
  echo "$WANT" > "$STAMP"
fi

if ! sd_works "$SD_BIN"; then
  echo "sd-cli is missing or doesn't run. Check: ls $BUILD_DIR/bin"
  echo "Older versions name it 'sd'; if so run the server with SD_BIN=./$BUILD_DIR/bin/sd"
  exit 1
fi

if [[ "$NO_MODELS" == 1 ]]; then
  log "Build done ($WANT in $BUILD_DIR). Skipping model downloads (--no-models)."
  if [[ "$BACKEND" == cuda && "$HAS_DRIVER" == 0 ]]; then
    echo "Untested: run one --steps 1 generation on the GPU machine and check the log names a CUDA device."
  fi
  exit 0
fi

# ---------- 3. models ----------
mkdir -p "$MODELS/taesd"

fetch() {
  local repo="$1" file="$2" dest="$3" expected="$4"
  if [[ -s "$expected" ]]; then echo "have $expected (skipping)"
  else echo "downloading $repo/$file"; hf download "$repo" "$file" --local-dir "$dest"; fi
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
log "Done. Backend: $WANT ($BUILD_DIR)"
ls -lh "$MODELS" "$MODELS/taesd" | grep -v '^total'
cat <<'EOF'

Start the server (it picks build-cuda on a GPU box, build-cpu otherwise):
  pip install fastapi uvicorn
  uvicorn server:app --port 8000 --reload
EOF