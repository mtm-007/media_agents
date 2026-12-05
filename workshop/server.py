# server.py  —  pip install fastapi uvicorn diffusers transformers accelerate sentencepiece pillow torch
import base64, io, torch
from fastapi import FastAPI
from pydantic import BaseModel
from PIL import Image
from diffusers import FluxKontextPipeline, FluxPipeline

app = FastAPI()
_kontext = _schnell = None

def kontext():
    global _kontext
    if _kontext is None:
        _kontext = FluxKontextPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-Kontext-dev", torch_dtype=torch.bfloat16
        ).to("cpu")
    return _kontext

def schnell():
    global _schnell
    if _schnell is None:
        _schnell = FluxPipeline.from_pretrained(
            "black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16
        ).to("cpu")
    return _schnell

class Req(BaseModel):
    prompt: str
    image: str | None = None      # data:image/png;base64,... for edits
    seed: int = 0
    steps: int = 28
    cfg_scale: float = 2.5

@app.post("/v1/genai/black-forest-labs/flux.1-kontext-dev")
def gen(r: Req):
    g = torch.Generator("cpu").manual_seed(r.seed)
    if r.image:  # image edit -> Kontext
        img = Image.open(io.BytesIO(base64.b64decode(r.image.split(",")[-1]))).convert("RGB")
        out = kontext()(image=img, prompt=r.prompt, guidance_scale=r.cfg_scale,
                        num_inference_steps=r.steps, generator=g).images[0]
    else:        # text-only -> schnell (fast, 4 steps)
        out = schnell()(prompt=r.prompt, num_inference_steps=4, guidance_scale=0.0,
                        height=768, width=768, generator=g).images[0]
    buf = io.BytesIO(); out.save(buf, "PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    # Include both common shapes so your parser works either way
    return {"image": b64, "artifacts": [{"base64": b64, "finishReason": "SUCCESS", "seed": r.seed}]}