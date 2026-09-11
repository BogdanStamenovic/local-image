#!/usr/bin/env python3
"""Set up the local image-generation pipeline: ComfyUI, the GGUF loader node, a
CUDA venv, and the FLUX.2 klein 4B weights (~12 GB, from public HuggingFace repos,
no token). Writes a config file the skill's imagegen.py reads for its paths.

This is the heavy, GPU-bound server half. The light half is skills/local-image/imagegen.py,
which only talks HTTP to the server it starts. Splitting along that boundary is the point:
a machine that just wants to drive a server elsewhere sets COMFY_URL and skips all of this.

Non-interactive by design so `ownbox install local-image` can run it with no terminal:
every choice has an environment variable and a default, and nothing prompts. Under time
or disk pressure, pass --models-dir to put the 20 GB of venv+weights on a roomy disk.

    LOCAL_IMAGE_COMFY_DIR    where ComfyUI is cloned (default ~/.local/share/local-image/ComfyUI)
    LOCAL_IMAGE_MODELS_DIR   weights root (default <base>/models)
    LOCAL_IMAGE_IO_DIR       input/output staging (default <base>/io)

Exit codes: 0 success, 1 failure, 130 interrupt.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

COMFY_REPO = "https://github.com/comfyanonymous/ComfyUI.git"
COMFY_PIN = "6c53f8c9a06d95f3d847009ceaae55c624169247"
GGUF_REPO = "https://github.com/city96/ComfyUI-GGUF.git"
GGUF_PIN = "6ea2651"

# (huggingface repo id, path within the repo, destination subdir under the weights root)
WEIGHTS = [
    ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q8_0.gguf", "diffusion_models"),
    ("Comfy-Org/vae-text-encorder-for-flux-klein-4b",
     "split_files/text_encoders/qwen_3_4b.safetensors", "text_encoders"),
    ("Comfy-Org/vae-text-encorder-for-flux-klein-4b",
     "split_files/vae/flux2-vae.safetensors", "vae"),
]

BASE = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "local-image"
CONFIG_PATH = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "local-image" / "config.json"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def run(cmd, **kw):
    log("  $", " ".join(str(c) for c in cmd))
    subprocess.run(cmd, check=True, **kw)


def clone_pinned(repo, pin, dest: Path, dry: bool):
    if dest.exists():
        log(f"  {dest} already present, leaving it")
        return
    if dry:
        log(f"  would clone {repo} @ {pin} -> {dest}")
        return
    run(["git", "clone", "--filter=blob:none", repo, str(dest)])
    run(["git", "-C", str(dest), "checkout", pin])


def make_venv(comfy: Path, dry: bool) -> Path:
    py = comfy / ".venv" / "bin" / "python"
    if py.exists():
        log(f"  venv already present at {py}")
        return py
    if dry:
        log(f"  would create venv at {comfy}/.venv and install ComfyUI requirements + gguf + huggingface_hub")
        return py
    if shutil.which("uv"):
        run(["uv", "venv", str(comfy / ".venv")])
        pip = ["uv", "pip", "install", "--python", str(py)]
    else:
        run([sys.executable, "-m", "venv", str(comfy / ".venv")])
        pip = [str(py), "-m", "pip", "install"]
    run([*pip, "--upgrade", "pip"]) if pip[0] != "uv" else None
    run([*pip, "-r", str(comfy / "requirements.txt")])
    # The GGUF custom node needs its own deps; huggingface_hub does the weight pull.
    run([*pip, "gguf", "huggingface_hub[hf_transfer]"])
    return py


def link_models(comfy: Path, models: Path, dry: bool):
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (models / sub).mkdir(parents=True, exist_ok=True) if not dry else log(f"  would mkdir {models/sub}")
    link = comfy / "models"
    if dry:
        log(f"  would point {link} -> {models}")
        return
    if link.is_symlink() or link.exists():
        if link.is_symlink() and Path(os.readlink(link)) == models:
            return
        # ComfyUI ships a stock models/ dir; replace it with our weights root.
        if link.is_symlink() or link.is_file():
            link.unlink()
        else:
            shutil.rmtree(link)
    link.symlink_to(models, target_is_directory=True)


def download_weights(py: Path, models: Path, dry: bool):
    for repo, path, sub in WEIGHTS:
        dest = models / sub / Path(path).name
        if dest.exists():
            log(f"  {dest.name} present, skipping")
            continue
        if dry:
            log(f"  would download {repo}:{path} -> {dest}")
            continue
        # Use the venv's huggingface_hub so hf_transfer is available; public repos, no token.
        code = (
            "import os,shutil;os.environ.setdefault('HF_HUB_ENABLE_HF_TRANSFER','1');"
            "from huggingface_hub import hf_hub_download;"
            f"p=hf_hub_download({repo!r},{path!r});"
            f"shutil.copy2(p,{str(dest)!r})"
        )
        (models / sub).mkdir(parents=True, exist_ok=True)
        run([str(py), "-c", code])


def write_config(comfy: Path, models: Path, io: Path, dry: bool):
    cfg = {"comfy_dir": str(comfy), "models_dir": str(models), "io_dir": str(io)}
    if dry:
        log(f"  would write {CONFIG_PATH}: {cfg}")
        return
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    log(f"  wrote {CONFIG_PATH}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comfy-dir", default=os.environ.get("LOCAL_IMAGE_COMFY_DIR") or str(BASE / "ComfyUI"))
    p.add_argument("--models-dir", default=os.environ.get("LOCAL_IMAGE_MODELS_DIR") or str(BASE / "models"))
    p.add_argument("--io-dir", default=os.environ.get("LOCAL_IMAGE_IO_DIR") or str(BASE / "io"))
    p.add_argument("--dry-run", action="store_true", help="print every step without touching disk or network")
    p.add_argument("--skip-weights", action="store_true", help="set everything up but do not download the 12 GB")
    a = p.parse_args(argv)

    comfy = Path(a.comfy_dir).expanduser()
    models = Path(a.models_dir).expanduser()
    io = Path(a.io_dir).expanduser()

    log(f"ComfyUI:  {comfy}")
    log(f"weights:  {models}   (~12 GB)")
    log(f"io:       {io}")
    if a.dry_run:
        log("--- DRY RUN, nothing will change ---")

    try:
        log("[1/6] ComfyUI")
        clone_pinned(COMFY_REPO, COMFY_PIN, comfy, a.dry_run)
        log("[2/6] GGUF loader node")
        clone_pinned(GGUF_REPO, GGUF_PIN, comfy / "custom_nodes" / "ComfyUI-GGUF", a.dry_run)
        log("[3/6] venv + dependencies")
        py = make_venv(comfy, a.dry_run)
        log("[4/6] weights layout")
        link_models(comfy, models, a.dry_run)
        if not a.dry_run:
            (io / "input").mkdir(parents=True, exist_ok=True)
            (io / "output").mkdir(parents=True, exist_ok=True)
        log("[5/6] weights download")
        if a.skip_weights:
            log("  --skip-weights: leaving weights to be fetched on first run")
        else:
            download_weights(py, models, a.dry_run)
        log("[6/6] config")
        write_config(comfy, models, io, a.dry_run)
    except subprocess.CalledProcessError as exc:
        log(f"error: a setup step failed: {exc}")
        return 1
    except OSError as exc:
        log(f"error: {exc}")
        return 1

    log("done. Try: imagegen.py status")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("interrupted")
        sys.exit(130)
