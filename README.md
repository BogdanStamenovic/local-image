# local-image

Generate and edit photorealistic images locally with FLUX.2 klein 4B, driven through a local
ComfyUI server. One model does both text-to-image generation and instruction-based editing.
Nothing leaves the machine — no API, no network at inference time.

It ships as a [Claude Code skill](https://docs.claude.com/en/docs/claude-code/skills): install it
and Claude Code can make and retouch images on your GPU. The command works standalone too.

## How it works

Two halves, split on the resource boundary:

- **The server** — ComfyUI + a CUDA venv + ~12 GB of weights. Heavy, GPU-bound, set up once.
- **The client** — `skills/local-image/imagegen.py`, ~350 lines of stdlib Python. It builds a
  ComfyUI node graph, POSTs it over HTTP, and starts the server if it is not already running.

The client is what the skill drives. Point `COMFY_URL` at a server on another host and the client
needs none of the heavy half.

## Install

With [ownbox](https://github.com/BogdanStamenovic/ownbox):

```bash
ownbox install local-image
```

That runs `install.py`, which clones ComfyUI (pinned) and the GGUF loader node (pinned), builds a
venv, downloads the three weight files from public HuggingFace repos (no token), and writes
`~/.config/local-image/config.json`. The skill is linked into `~/.claude/skills/local-image`.

Or by hand:

```bash
git clone https://github.com/BogdanStamenovic/local-image.git
cd local-image
python3 install.py                      # or: --models-dir /big/disk  on a tight root
```

Preview every step without touching disk or network:

```bash
python3 install.py --dry-run
```

## Use

```bash
imagegen.py gen "candid photo, 85mm f/1.4, golden hour" -o out.png
imagegen.py edit photo.jpg "add a red scarf around his neck" -o out.png
imagegen.py status          # server + weights state
imagegen.py stop            # free RAM/VRAM when a batch is done
```

Full guidance — the additive scene-building recipe, prompt style, and the failure modes — is in
[`skills/local-image/SKILL.md`](skills/local-image/SKILL.md).

## Configuration

`imagegen.py` reads paths from `~/.config/local-image/config.json`, each overridable per run:

| variable | config key | meaning |
|---|---|---|
| `LOCAL_IMAGE_COMFY_DIR` | `comfy_dir` | ComfyUI checkout (holds `main.py` and `.venv`) |
| `LOCAL_IMAGE_MODELS_DIR` | `models_dir` | weights root: `diffusion_models/`, `text_encoders/`, `vae/` |
| `LOCAL_IMAGE_IO_DIR` | `io_dir` | input/output/temp staging |
| `COMFY_URL` | — | a ComfyUI server already running elsewhere; skips launching one |

## Measured

On an RTX 4060 (8 GB):

| | time | peak VRAM |
|---|---|---|
| generate 1024² | ~16 s | 7.3 GiB |
| edit 1024² | ~22 s | 7.3 GiB |

Plus ~9 s server startup on the first call and weight-load on the first generation. The server
stays warm between calls; stop it after a batch.

## Requirements

- An NVIDIA GPU with a driver new enough for the CUDA 12.8 PyTorch wheels (no system CUDA toolkit
  needed — Torch ships its own runtime). 8 GB VRAM is enough for 1024².
- ~20 GB of free disk for the venv and weights. On a small root disk, install with `--models-dir`
  pointing at a roomy volume.
- `git`, and either `uv` (preferred) or a Python that can build a venv.

## Limitations

- **GPU only.** There is no CPU fallback; a machine without a supported NVIDIA GPU cannot run the
  server (it can still be a client against a remote `COMFY_URL`).
- **8 GB is the floor for 1024².** Peak VRAM sits at 7.3 of 8 GiB, leaving no headroom — anything
  else on the card (e.g. a local LLM) will contend, so the skill stops the server after a batch.
- **Prompt-driven editing only.** No mask inpainting, no upscaling, no ControlNet.
- **A 4B model at Q8.** Long in-image text, dense crowds and fine typography break down.
- **Two people in one edit pass is unreliable** — use the sequential add-one-at-a-time recipe.
- **Not exercised end to end from this repo yet.** The client and the installer's dry run are
  tested; a full from-scratch `install.py` (a 12 GB download + venv build) has not been run from
  this checkout — it was factored out of a working setup, not rebuilt from zero.

## License

MIT (this wrapper and skill). FLUX.2 klein 4B is Apache-2.0; ComfyUI and the GGUF loader node
carry their own licenses.
