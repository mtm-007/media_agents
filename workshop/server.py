"""
server.py: OpenAI-style image endpoint backed by stable-diffusion.cpp.

Run from ~/media_agents/workshop:
    uvicorn server:app --port 8000 --reload
    MODEL=sdxl-turbo uvicorn server:app --port 8000

Client side:
    os.environ["IMAGE_ENDPOINT"] = "http://localhost:8000"

Model-specific settings live in model_profiles.py. This file has none.
Backend: build-cuda if an NVIDIA GPU is present and that binary exists, else build-cpu.

Env vars: MODEL, SD_BIN, MODELS, OUT_DIR, THREADS, USE_TAESD
          and per-run overrides of the profile: STEPS, CFG, MAX_SIDE, TAESD



hf download madebyollin/taesd diffusion_pytorch_model.safetensors --local-dir models/taesd
./stable-diffusion.cpp/build/bin/sd-cli -m models/sd_turbo.safetensors --taesd models/taesd/diffusion_pytorch_model.safetensors \
  -p "a telescope" --steps 4 --cfg-scale 1.0 --sampling-method euler -W 512 -H 512 -o test.png
  
"""
import base64, subprocess, os, threading, time, sys
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from uuid import uuid4
from fastapi.responses import FileResponse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model_profiles import get_profile, resolve_args, model_files

def _has_gpu() -> bool:
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False

# ---------- backend ----------
SD_ROOT = HERE / "stable-diffusion.cpp"
CUDA_BIN = SD_ROOT / "build-cuda/bin/sd-cli"
CPU_BIN = SD_ROOT / "build-cpu/bin/sd-cli"
ON_GPU = _has_gpu() and CUDA_BIN.exists()
BACKEND = "cuda" if ON_GPU else "cpu"
SD = os.getenv("SD_BIN") or str(CUDA_BIN if ON_GPU else CPU_BIN)
THREADS = int(os.getenv("THREADS", str(len(os.sched_getaffinity(0)))))

# ---------- model (from model_profiles.py) ----------
M = os.getenv("MODELS", str(HERE / "models"))
MODEL, P = get_profile()
MODEL_ARGS = resolve_args(P, M, ON_GPU)
STEPS = int(os.getenv("STEPS", P.steps))
CFG = float(os.getenv("CFG", P.cfg))
MAX_SIDE = int(os.getenv("MAX_SIDE", P.max_side))
TAESD = os.getenv("TAESD", f"{M}/{P.taesd}" if P.taesd else "")
USE_TAESD = bool(TAESD) and os.getenv("USE_TAESD", "0" if ON_GPU else "1") == "1"   # only pays off on CPU

OUT_DIR = Path(os.getenv("OUT_DIR", HERE))
lock = threading.Lock()                       # one generation at a time
app = FastAPI()

missing = [f for f in model_files(P, M) if not os.path.exists(f)]
print(f"[server] model={MODEL} backend={BACKEND} sd={SD} exists={os.path.exists(SD)}")
print(f"[server] steps={STEPS} cfg={CFG} sampler={P.sampler} max_side={MAX_SIDE} threads={THREADS}")
print(f"[server] taesd={TAESD or '-'} use={USE_TAESD}")
print(f"[server] output dir={OUT_DIR}")
if missing:
    print(f"[server] WARNING missing model files: {missing}  (run: python model_profiles.py)")

class Req(BaseModel):
    model: str | None = None                  # accepted, ignored: the server's MODEL decides
    prompt: str
    size: str = "512x512"
    seed: int = 0
    response_format: str = "b64_json"
    num_inference_steps: int | None = None
    n: int = 1

def parse_size(s: str):
    try:
        w, h = (int(x) for x in s.lower().split("x"))
    except Exception:
        w = h = 512
    scale = min(1.0, MAX_SIDE / max(w, h))
    snap = lambda v: max(256, int(v * scale) // 64 * 64)
    return snap(w), snap(h)


def _build_cmd(prompt, steps, w, h, seed, out, mode):
    cmd = [SD, "-M", mode, *MODEL_ARGS,
           "-p", prompt, "--steps", str(steps),
           "--cfg-scale", str(CFG), "--sampling-method", P.sampler,
           "-s", str(seed), "-W", str(w), "-H", str(h),
           "-t", str(THREADS), "-o", out]
    if mode == "vid_gen":
        cmd += ["--video-frames", str(P.frames)]   # VERIFY: sd-cli --help | grep -iE "video|frames|fps"
    if USE_TAESD and os.path.exists(TAESD):
        cmd += ["--taesd", TAESD]
    return cmd

def _run(cmd):
    """Run sd-cli, echo its output live, return (returncode, output tail)."""
    tail = b""
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except FileNotFoundError as e:
        return 127, f"sd binary not found: {e}"
    while True:
        chunk = os.read(proc.stdout.fileno(), 4096)
        if not chunk:
            break
        sys.stdout.buffer.write(chunk); sys.stdout.buffer.flush()
        tail = (tail + chunk)[-3000:]
    return proc.wait(), tail.decode(errors="replace")[-1500:]


@app.get("/health")
def health():
    return {"model": MODEL, "backend": BACKEND, "steps": STEPS, "max_side": MAX_SIDE,
            "missing_files": missing}


@app.post("/v1/images/generations")
def generate(r: Req):
    if P.mode != "img_gen":
        raise HTTPException(400, f"model '{MODEL}' is a video model; use /v1/videos/generations")
    if missing:
        raise HTTPException(500, f"model '{MODEL}' files missing: {missing}")
    w, h = parse_size(r.size)
    steps = r.num_inference_steps if (P.honor_steps and r.num_inference_steps) else STEPS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = str(OUT_DIR / f"img_{datetime.now():%Y%m%d-%H%M%S}_s{r.seed}.png")
    with lock:
        t0 = time.time()
        rc, tail = _run(_build_cmd(r.prompt, steps, w, h, r.seed, out, "img_gen"))
        print(f"\n[sd-cli] {time.time()-t0:.1f}s model={MODEL} backend={BACKEND} steps={steps} {w}x{h} rc={rc}")
        if rc or not os.path.exists(out):
            raise HTTPException(500, tail)
        b64 = base64.b64encode(open(out, "rb").read()).decode()
    return {"created": int(time.time()), "data": [{"b64_json": b64}],
            "timing": {"total_s": round(time.time() - t0, 1)}}


class VidReq(BaseModel):
    prompt: str
    size: str = "480x480"
    seed: int = 0
    num_inference_steps: int | None = None

jobs: dict = {}

def _run_video(job_id: str, r: VidReq):
    w, h = parse_size(r.size)
    steps = r.num_inference_steps if (P.honor_steps and r.num_inference_steps) else STEPS
    name = f"vid_{datetime.now():%Y%m%d-%H%M%S}_s{r.seed}{P.out_ext}"
    out = str(OUT_DIR / name)
    with lock:                                   # same lock as images: one model in memory at a time
        jobs[job_id]["status"] = "running"
        t0 = time.time()
        rc, tail = _run(_build_cmd(r.prompt, steps, w, h, r.seed, out, "vid_gen"))
    if rc or not os.path.exists(out):
        jobs[job_id] = {"status": "failed", "error": tail}
    else:
        jobs[job_id] = {"status": "done", "file": name, "url": f"/v1/videos/files/{name}",
                        "total_s": round(time.time() - t0, 1)}

@app.post("/v1/videos/generations")
def submit(r: VidReq):
    if P.mode != "vid_gen":
        raise HTTPException(400, f"model '{MODEL}' is an image model; use /v1/images/generations")
    if missing:
        raise HTTPException(500, f"model '{MODEL}' files missing: {missing}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    job_id = uuid4().hex[:12]
    jobs[job_id] = {"status": "queued"}
    threading.Thread(target=_run_video, args=(job_id, r), daemon=True).start()
    return {"id": job_id, "status": "queued"}

@app.get("/v1/videos/generations/{job_id}")
def poll(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "unknown job")
    return jobs[job_id]

@app.get("/v1/videos/files/{name}")
def download(name: str):
    f = OUT_DIR / Path(name).name                # .name blocks path traversal
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f)