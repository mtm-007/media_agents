"""
server.py

Run from ~/media_agents/workshop:
    uvicorn server:app --port 8000 --reload

Client side:
    os.environ["IMAGE_ENDPOINT"] = "http://localhost:8000"

Backend is chosen at startup: build-cuda if an NVIDIA GPU is present and that
binary exists, otherwise build-cpu.

Optional env vars: SD_BIN, MODELS, CKPT, TAESD, USE_TAESD, STEPS, MAX_SIDE,
                   THREADS, OUT_DIR
    e.g. THREADS=2 STEPS=2 uvicorn server:app --port 8000 --reload


hf download madebyollin/taesd diffusion_pytorch_model.safetensors --local-dir models/taesd
./stable-diffusion.cpp/build/bin/sd-cli -m models/sd_turbo.safetensors --taesd models/taesd/diffusion_pytorch_model.safetensors \
  -p "a telescope" --steps 4 --cfg-scale 1.0 --sampling-method euler -W 512 -H 512 -o test.png
  
"""

# pip install fastapi uvicorn
import base64, subprocess, os, threading, time, sys
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent

def _has_gpu() -> bool:
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False

SD_ROOT = HERE / "stable-diffusion.cpp"
CUDA_BIN = SD_ROOT / "build-cuda/bin/sd-cli"
CPU_BIN = SD_ROOT / "build-cpu/bin/sd-cli"
ON_GPU = _has_gpu() and CUDA_BIN.exists()
SD = os.getenv("SD_BIN") or str(CUDA_BIN if ON_GPU else CPU_BIN)

M = os.getenv("MODELS", str(HERE / "models"))
CKPT = os.getenv("CKPT", "sd_turbo.safetensors")
TAESD = os.getenv("TAESD", f"{M}/taesd/diffusion_pytorch_model.safetensors")
USE_TAESD = os.getenv("USE_TAESD", "0" if ON_GPU else "1") == "1"   # only pays off on CPU
STEPS = int(os.getenv("STEPS", "4"))          # turbo is built for 1-4 steps
MAX_SIDE = int(os.getenv("MAX_SIDE", "512"))  # SD-Turbo degrades above 512
THREADS = int(os.getenv("THREADS", str(len(os.sched_getaffinity(0)))))
OUT_DIR = Path(os.getenv("OUT_DIR", HERE))
lock = threading.Lock()                       # one generation at a time
app = FastAPI()

print(f"[server] backend={'cuda' if ON_GPU else 'cpu'} sd={SD} exists={os.path.exists(SD)}")
print(f"[server] ckpt={M}/{CKPT} exists={os.path.exists(f'{M}/{CKPT}')}")
print(f"[server] taesd={TAESD} use={USE_TAESD} exists={os.path.exists(TAESD)}")
print(f"[server] threads={THREADS} steps={STEPS} max_side={MAX_SIDE}")
print(f"[server] output dir={OUT_DIR}")

class Req(BaseModel):
    model: str | None = None
    prompt: str
    size: str = "512x512"
    seed: int = 0
    response_format: str = "b64_json"
    num_inference_steps: int | None = None    # accepted, deliberately ignored
    n: int = 1

def parse_size(s: str):
    try:
        w, h = (int(x) for x in s.lower().split("x"))
    except Exception:
        w = h = 512
    scale = min(1.0, MAX_SIDE / max(w, h))
    snap = lambda v: max(256, int(v * scale) // 64 * 64)
    return snap(w), snap(h)

@app.post("/v1/images/generations")
def generate(r: Req):
    w, h = parse_size(r.size)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = str(OUT_DIR / f"img_{datetime.now():%Y%m%d-%H%M%S}_s{r.seed}.png")
    with lock:
        cmd = [SD, "-M", "img_gen",
               "-m", f"{M}/{CKPT}",
               "-p", r.prompt, "--steps", str(STEPS),
               "--cfg-scale", "1.0", "--sampling-method", "euler",
               "-s", str(r.seed), "-W", str(w), "-H", str(h),
               "-t", str(THREADS), "-o", out]
        if USE_TAESD and os.path.exists(TAESD):
            cmd += ["--taesd", TAESD]

        t0 = time.time()
        tail = b""
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT)  # merge both streams
        except FileNotFoundError as e:
            raise HTTPException(500, f"sd binary not found: {e}")

        # Raw chunks, not lines: the progress bar redraws with \r
        while True:
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                break
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            tail = (tail + chunk)[-3000:]
        rc = proc.wait()

        print(f"\n[sd-cli] {time.time()-t0:.1f}s, backend={'cuda' if ON_GPU else 'cpu'}, "
              f"threads={THREADS}, taesd={USE_TAESD}, rc={rc}")
        if rc or not os.path.exists(out):
            raise HTTPException(500, tail.decode(errors="replace")[-1500:])
        b64 = base64.b64encode(open(out, "rb").read()).decode()
    return {"created": int(time.time()),
            "data": [{"b64_json": b64}],
            "timing": {"total_s": round(time.time() - t0, 1)}}