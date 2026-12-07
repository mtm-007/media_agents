"""
model_profiles.py: every model-specific setting lives here. server.py never names a model.

Add a model = add one entry to PROFILES. Then:
    MODEL=<name> uvicorn server:app --port 8000

Check what's downloaded and how to fetch the rest (run from the workshop folder):
    python model_profiles.py
"""
from dataclasses import dataclass, field
import os

DEFAULT_MODEL = "sd-turbo"
MODEL_EXTS = (".safetensors", ".gguf", ".ckpt")


@dataclass(frozen=True)
class Profile:
    args: list                      # sd-cli model flags; filenames resolve inside the models dir
    steps: int                      # default sampling steps
    cfg: float                      # default CFG scale
    sampler: str = "euler"
    max_side: int = 512             # server caps the longest side to this
    honor_steps: bool = False       # True: use the client's num_inference_steps (non-distilled models)
    taesd: str | None = None        # tiny-VAE file inside the models dir (CPU speedup), if one exists for this family
    cpu_args: list = field(default_factory=list)   # extra sd-cli flags on the CPU build
    gpu_args: list = field(default_factory=list)   # extra sd-cli flags on the CUDA build (e.g. offload options)
    downloads: list = field(default_factory=list)  # shell commands that fetch the files

    mode: str = "img_gen"                # "img_gen" or "vid_gen"
    frames: int = 0                      # video only
    fps: int = 16                        # video only
    extra_args: list = field(default_factory=list)   # model-specific flags, e.g. high-noise model, flow shift
    out_ext: str = ".png"                # video: whatever sd-cli writes (check below)


# Values are starting points from memory: verify filenames on each repo's page and tune steps/cfg.
PROFILES: dict[str, Profile] = {
    "sd-turbo": Profile(
        args=["-m", "sd_turbo.safetensors"],
        steps=4, cfg=1.0, max_side=512,
        taesd="taesd/diffusion_pytorch_model.safetensors",
        downloads=[
            "hf download stabilityai/sd-turbo sd_turbo.safetensors --local-dir models",
            "hf download madebyollin/taesd diffusion_pytorch_model.safetensors --local-dir models/taesd",
        ],
    ),
    "sdxl-turbo": Profile(
        args=["-m", "sd_xl_turbo_1.0_fp16.safetensors"],
        steps=4, cfg=1.0, max_side=512,
        downloads=["hf download stabilityai/sdxl-turbo sd_xl_turbo_1.0_fp16.safetensors --local-dir models"],
    ),
    "sdxl": Profile(
        args=["-m", "sd_xl_base_1.0.safetensors"],
        steps=25, cfg=7.0, max_side=1024, honor_steps=True,
        downloads=["hf download stabilityai/stable-diffusion-xl-base-1.0 sd_xl_base_1.0.safetensors --local-dir models"],
    ),
    "flux-schnell": Profile(
        args=["--diffusion-model", "flux1-schnell-Q4_K_S.gguf",
              "--vae", "ae.safetensors",
              "--clip_l", "clip_l.safetensors",
              "--t5xxl", "t5-v1_1-xxl-encoder-Q4_K_M.gguf",
              "--vae-tiling"],
        steps=4, cfg=1.0, max_side=768,
        downloads=[
            "hf download city96/FLUX.1-schnell-gguf flux1-schnell-Q4_K_S.gguf --local-dir models",
            "hf download city96/t5-v1_1-xxl-encoder-gguf t5-v1_1-xxl-encoder-Q4_K_M.gguf --local-dir models",
            "hf download comfyanonymous/flux_text_encoders clip_l.safetensors --local-dir models",
            "# gated: accept the license on black-forest-labs/FLUX.1-schnell and run 'hf auth login' first",
            "hf download black-forest-labs/FLUX.1-schnell ae.safetensors --local-dir models",
        ],
    ),
    "wan2.1-t2v-1.3b": Profile(
        mode="vid_gen",
        args=["--diffusion-model", "wan2.1_t2v_1.3B_Q8_0.gguf",
            "--vae", "wan_2.1_vae.safetensors",
            "--t5xxl", "umt5-xxl-encoder-Q8_0.gguf"],
        steps=20, cfg=6.0, max_side=480, frames=33, fps=16,
        honor_steps=True, out_ext=".webm",
        downloads=["# check the sd.cpp docs for the exact Wan file list"],
),
}


def get_profile(name: str | None = None) -> tuple[str, Profile]:
    name = name or os.getenv("MODEL", DEFAULT_MODEL)
    if name not in PROFILES:
        raise SystemExit(f"Unknown MODEL={name!r}. Choose from: {', '.join(PROFILES)}")
    return name, PROFILES[name]


def resolve_args(p: Profile, models_dir: str, on_gpu: bool) -> list[str]:
    """Model flags with filenames turned into full paths, plus backend-specific extras."""
    args = [f"{models_dir}/{a}" if a.endswith(MODEL_EXTS) else a for a in p.args]
    #return args + (p.gpu_args if on_gpu else p.cpu_args)
    return args + p.extra_args + (p.gpu_args if on_gpu else p.cpu_args)


def model_files(p: Profile, models_dir: str) -> list[str]:
    return [f"{models_dir}/{a}" for a in p.args if a.endswith(MODEL_EXTS)]


if __name__ == "__main__":
    from pathlib import Path
    mdir = os.getenv("MODELS", str(Path(__file__).resolve().parent / "models"))
    for name, p in PROFILES.items():
        files = model_files(p, mdir)
        ok = all(os.path.exists(f) for f in files)
        print(f"\n[{'ready' if ok else 'missing'}] {name}  (steps={p.steps} cfg={p.cfg} max_side={p.max_side})")
        for f in files:
            print(f"   {'ok     ' if os.path.exists(f) else 'MISSING'} {f}")
        if not ok:
            for cmd in p.downloads:
                print(f"   {cmd}")