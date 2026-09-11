#!/usr/bin/env python3
"""Generate or edit images locally with FLUX.2 klein 4B, driven through ComfyUI.

Talks to a ComfyUI server over its HTTP API, starting one if it is not already up.
Prints the absolute path of the written image to stdout; everything else goes to stderr.

Paths are resolved from a config file written by install.py, overridable per-run by
environment variables, so the same script works on the box it was built on and on a
fresh install with a different weights location:

    LOCAL_IMAGE_COMFY_DIR   ComfyUI checkout (holds main.py and the .venv)
    LOCAL_IMAGE_MODELS_DIR  weights root (holds diffusion_models/, text_encoders/, vae/)
    LOCAL_IMAGE_IO_DIR      input/output/temp staging
    COMFY_URL               a ComfyUI server already running elsewhere (skips launching one)

Exit codes: 0 success, 1 failure, 130 interrupt.
"""
from __future__ import annotations
import argparse, json, os, random, shutil, subprocess, sys, time, urllib.error, urllib.request, uuid
from pathlib import Path

DIT = "flux-2-klein-4b-Q8_0.gguf"
TE  = "qwen_3_4b.safetensors"
VAE = "flux2-vae.safetensors"

CONFIG_PATH = Path(
    os.environ.get("LOCAL_IMAGE_CONFIG")
    or (Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "local-image" / "config.json")
)


def _load_config() -> dict:
    if CONFIG_PATH.is_file():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


_CFG = _load_config()
_DEFAULT_BASE = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "local-image"


def _resolve(env_key: str, cfg_key: str, default: Path) -> str:
    """Environment overrides the config file, which overrides the built-in default."""
    return os.path.expanduser(os.environ.get(env_key) or _CFG.get(cfg_key) or str(default))


SRV     = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
COMFY   = _resolve("LOCAL_IMAGE_COMFY_DIR", "comfy_dir", _DEFAULT_BASE / "ComfyUI")
MODELS  = _resolve("LOCAL_IMAGE_MODELS_DIR", "models_dir", _DEFAULT_BASE / "models")
IO      = _resolve("LOCAL_IMAGE_IO_DIR", "io_dir", _DEFAULT_BASE / "io")
PY      = os.path.join(COMFY, ".venv/bin/python")
INPUT   = os.path.join(IO, "input")
OUTPUT  = os.path.join(IO, "output")

def log(*a): print(*a, file=sys.stderr, flush=True)

# ---------------------------------------------------------------- graph build
class G:
    def __init__(self): self.n, self.i = {}, 0
    def add(self, cls, **inputs):
        self.i += 1; k = str(self.i); self.n[k] = {"class_type": cls, "inputs": inputs}; return k
def L(n, s=0): return [n, s]

def build(prompt, seed, prefix, steps, images=None, width=1024, height=1024, megapixels=1.0):
    """klein 4B distilled: cfg 1.0, Flux2Scheduler + SamplerCustomAdvanced, euler.

    For edits the reference image is attached to BOTH positive and negative conditioning
    as a ReferenceLatent, and the output is sized from the (rescaled) reference so the
    result lines up with the input instead of being reframed.
    """
    g = G()
    m = g.add("UnetLoaderGGUF", unet_name=DIT)
    c = g.add("CLIPLoader", clip_name=TE, type="flux2", device="default")
    v = g.add("VAELoader", vae_name=VAE)
    pos = g.add("CLIPTextEncode", clip=L(c), text=prompt)
    neg = g.add("ConditioningZeroOut", conditioning=L(pos))
    if images:
        # Each reference is encoded and chained onto BOTH positive and negative as its own
        # ReferenceLatent. Order matters to the model: image 1 is the scene the result should
        # look like, later ones are things to take content from ("the person in image 2").
        first_scaled = None
        for img in images:
            li = g.add("LoadImage", image=img, upload="image")
            sc = g.add("ImageScaleToTotalPixels", image=L(li), upscale_method="nearest-exact",
                       megapixels=megapixels, resolution_steps=1)
            enc = g.add("VAEEncode", pixels=L(sc), vae=L(v))
            pos = g.add("ReferenceLatent", conditioning=L(pos), latent=L(enc))
            neg = g.add("ReferenceLatent", conditioning=L(neg), latent=L(enc))
            if first_scaled is None: first_scaled = sc
        gs = g.add("GetImageSize", image=L(first_scaled))
        w, h = L(gs, 0), L(gs, 1)
    else:
        w, h = width, height
    lat = g.add("EmptyFlux2LatentImage", width=w, height=h, batch_size=1)
    sig = g.add("Flux2Scheduler", steps=steps, width=w, height=h)
    smp = g.add("KSamplerSelect", sampler_name="euler")
    gd  = g.add("CFGGuider", model=L(m), positive=L(pos), negative=L(neg), cfg=1.0)
    noi = g.add("RandomNoise", noise_seed=seed)
    s   = g.add("SamplerCustomAdvanced", noise=L(noi), guider=L(gd), sampler=L(smp),
                sigmas=L(sig), latent_image=L(lat))
    d   = g.add("VAEDecode", samples=L(s), vae=L(v))
    g.add("SaveImage", images=L(d), filename_prefix=prefix)
    return g.n

def has_loadimage(wf):
    """ComfyUI prunes branches that are not ancestors of an output, which would silently
    turn an edit into a plain generation. Refuse rather than return a confident wrong result."""
    outs = [k for k, n in wf.items() if n["class_type"] == "SaveImage"]
    seen, stack = set(), list(outs)
    while stack:
        k = stack.pop()
        if k in seen: continue
        seen.add(k)
        for val in wf[k]["inputs"].values():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and val[0] in wf:
                stack.append(val[0])
    return any(wf[k]["class_type"] == "LoadImage" for k in seen)

# -------------------------------------------------------------------- server
def up(timeout=3):
    try:
        urllib.request.urlopen(f"{SRV}/system_stats", timeout=timeout); return True
    except Exception:
        return False

def ensure_server(wait=180):
    if up(): return True
    if not os.path.exists(PY):
        log(f"error: ComfyUI venv not found at {PY}"); return False
    log("ComfyUI not running - starting it (first request also loads ~12 GB of weights)")
    os.makedirs(OUTPUT, exist_ok=True); os.makedirs(INPUT, exist_ok=True)
    subprocess.Popen(
        [PY, "main.py", "--listen", "127.0.0.1", "--port", "8188",
         "--output-directory", OUTPUT, "--temp-directory", os.path.join(IO, "temp"),
         "--input-directory", INPUT],
        cwd=COMFY, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < wait:
        if up(): log(f"ComfyUI up in {time.time()-t0:.0f}s"); return True
        time.sleep(3)
    log("error: ComfyUI did not come up in time"); return False

def stop_server(wait=15):
    """Stop the local ComfyUI server and release its RAM/VRAM.

    Warm, the server holds several GB of RAM and VRAM. Startup is only ~9 s, so it is
    cheaper to stop it after a batch than to leave it resident on this box.
    """
    out = subprocess.run(["pgrep", "-f", "main[.]py --listen"], capture_output=True, text=True)
    pids = [p for p in out.stdout.split() if p.isdigit()]
    if not pids:
        log("ComfyUI is not running"); return True
    for pid in pids:
        subprocess.run(["kill", pid])
    t0 = time.time()
    while time.time() - t0 < wait:
        if not up(timeout=2): log(f"stopped ComfyUI (pid {', '.join(pids)})"); return True
        time.sleep(1)
    for pid in pids:
        subprocess.run(["kill", "-9", pid])
    log("force-killed ComfyUI"); return True


def submit(wf, timeout):
    cid = str(uuid.uuid4())
    req = urllib.request.Request(f"{SRV}/prompt",
                                 data=json.dumps({"prompt": wf, "client_id": cid}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        pid = json.loads(urllib.request.urlopen(req, timeout=60).read())["prompt_id"]
    except urllib.error.HTTPError as e:
        log("error: ComfyUI rejected the workflow:", e.read().decode()[:600]); return None
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            h = json.loads(urllib.request.urlopen(f"{SRV}/history/{pid}", timeout=30).read())
        except Exception:
            time.sleep(2); continue
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                log("error: generation failed:", json.dumps(st.get("messages", []))[:600]); return None
            if st.get("completed"):
                for o in h[pid].get("outputs", {}).values():
                    for im in o.get("images", []):
                        return os.path.join(OUTPUT, im["filename"])
                log("error: finished with no image"); return None
        time.sleep(2)
    log(f"error: timed out after {timeout}s"); return None

def deliver(src, out):
    if not out:
        return os.path.abspath(src)
    out = os.path.abspath(os.path.expanduser(out))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    shutil.copy2(src, out)
    return out

# ---------------------------------------------------------------------- main
def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="imagegen", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="generate an image from a text prompt")
    g.add_argument("prompt")
    g.add_argument("-o", "--out", help="write the image here (default: leave in ComfyUI output)")
    g.add_argument("--size", default="1024x1024", help="WxH, multiples of 16 (default 1024x1024)")
    g.add_argument("--steps", type=int, default=4, help="default 4; klein 4B is guidance-distilled")
    g.add_argument("--seed", type=int, help="default random")
    g.add_argument("--timeout", type=int, default=900)

    e = sub.add_parser("edit", help="edit an existing image with an instruction")
    e.add_argument("image", nargs="+",
                   help="one or more input images; the FIRST is the scene whose framing is kept, "
                        "later ones are extra references you can refer to as 'image 2', 'image 3'")
    e.add_argument("instruction", help='e.g. "add sunglasses on her face"')
    e.add_argument("-o", "--out")
    e.add_argument("--steps", type=int, default=4)
    e.add_argument("--seed", type=int)
    e.add_argument("--megapixels", type=float, default=1.0,
                   help="reference is rescaled to this before encoding (default 1.0)")
    e.add_argument("--timeout", type=int, default=900)

    sub.add_parser("status", help="report server and model state without generating")
    sub.add_parser("stop", help="stop the server and free its RAM/VRAM (run when a batch is done)")
    a = p.parse_args(argv)

    if a.cmd == "stop":
        stop_server(); return 0

    if a.cmd == "status":
        print(f"config:  {CONFIG_PATH}  {'found' if CONFIG_PATH.is_file() else 'not found (using defaults)'}")
        print(f"comfy:   {COMFY}  {'ok' if os.path.exists(PY) else 'venv MISSING'}")
        print(f"server:  {SRV}  {'up' if up() else 'down'}")
        ok = os.path.exists(PY)
        for label, path in (("model", f"diffusion_models/{DIT}"), ("encoder", f"text_encoders/{TE}"),
                            ("vae", f"vae/{VAE}")):
            fp = os.path.join(MODELS, path)
            present = os.path.exists(fp)
            ok &= present
            size = f"{os.path.getsize(fp)/1e9:.1f} GB" if present else "MISSING"
            print(f"{label:8} {size:>9}  {fp}")
        return 0 if ok else 1

    seed = a.seed if a.seed is not None else random.randrange(2**31)
    if not ensure_server():
        return 1

    if a.cmd == "gen":
        try:
            w, h = (int(x) for x in a.size.lower().split("x"))
        except ValueError:
            log(f"error: --size must look like 1024x1024, got {a.size!r}"); return 1
        wf = build(a.prompt, seed, "gen", a.steps, width=w, height=h)
    else:
        staged = []
        os.makedirs(INPUT, exist_ok=True)
        for one in a.image:
            src = os.path.abspath(os.path.expanduser(one))
            if not os.path.isfile(src):
                log(f"error: no such image: {src}"); return 1
            nm = f"in_{uuid.uuid4().hex[:10]}{os.path.splitext(src)[1] or '.png'}"
            shutil.copy2(src, os.path.join(INPUT, nm))
            staged.append(nm)
        wf = build(a.instruction, seed, "edit", a.steps, images=staged, megapixels=a.megapixels)
        if not has_loadimage(wf):
            log("error: reference image is not wired into the output; refusing to run"); return 1

    log(f"seed {seed} · {a.steps} steps" + (f" · {len(staged)} reference image(s)" if a.cmd=="edit" else ""))
    t0 = time.time()
    got = submit(wf, a.timeout)
    if not got:
        return 1
    dest = deliver(got, a.out)
    log(f"done in {time.time()-t0:.0f}s")
    print(dest)
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("interrupted"); sys.exit(130)
