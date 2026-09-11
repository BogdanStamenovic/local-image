---
name: local-image
description: Generate a photorealistic image from a text prompt, or edit an existing image by describing the change in words (add/remove an object, swap a background, change clothing, relight) - locally with FLUX.2 klein 4B, no API and no network. Use whenever an image needs to be created or altered: mockup art, a diagram backdrop, a photo composite, "photoshop X into this", test fixtures, or any request to draw, render, generate, or retouch a picture.
---

# Local image generation and editing

FLUX.2 klein 4B (Apache-2.0) driven through a local ComfyUI server. One model does both
generation and instruction-based editing. Everything runs on the GPU; nothing leaves the machine.

The server, its venv and the ~12 GB of weights are set up by `install.py` in this repo (or
`ownbox install local-image`). This skill is the thin client that drives them.

## Usage

The script starts the ComfyUI server itself if it is not already running. It prints the absolute
path of the written image to stdout and diagnostics to stderr, so `IMG=$(... )` captures the path.

```bash
~/.claude/skills/local-image/imagegen.py gen "prompt" -o ~/pic.png
```

```bash
~/.claude/skills/local-image/imagegen.py edit ~/photo.jpg "add a red scarf around his neck" -o ~/out.png
```

```bash
~/.claude/skills/local-image/imagegen.py status
```

**Stop the server when you are done.** It does not autostart at boot and it should not — but once
running it stays resident, holding roughly 4 GB RAM and 2.8 GB VRAM. Anything else on the GPU
(e.g. Ollama) competes for the same VRAM. Always run this at the end of a task that made images:

```bash
~/.claude/skills/local-image/imagegen.py stop
```

Stop it once per **batch**, not between images: a restart costs ~9 s, so killing it after every
single generation just pays that repeatedly. Generate everything you need, then stop.

Several reference images are allowed. The **first** sets the framing and is the scene you are
altering; later ones are extra material you refer to in the instruction as "image 2", "image 3":

```bash
imagegen.py edit scene.jpg person.jpg "place the man from image 2 into the courtyard of image 1" -o out.png
```

Two rules make this work, both learned the hard way:

1. **Straighten reference photos first.** Phone photos carry an EXIF orientation tag; ComfyUI
   feeds the raw pixels, so a portrait shot arrives rotated 90° and identity transfer degrades
   badly. Fix with `PIL.ImageOps.exif_transpose` before passing it in.
2. **One person per pass.** Asking for "left becomes image 2, right becomes image 3" blends the
   two references instead of assigning them. Run sequential single-reference edits, feeding each
   result into the next; the untouched parts of the frame survive intact.
3. **Stage empty, then add — never replace.** Generate the scene with *nobody* in it (props,
   lighting and background all settled), then add one person per edit pass. Adding into empty
   space transfers a likeness noticeably better than replacing an existing figure, because the
   model is not fighting a face that is already there. Clothing colour in particular survives
   the additive route and gets overridden by the replace route. It beat the replace approach
   head-to-head.

Useful flags: `--seed N` (reproducible; default random), `--size 1024x1024` (gen only, multiples
of 16), `--steps N` (default 4 — klein is guidance-distilled, more steps mostly wastes time),
`--megapixels` (edit only, reference rescale, default 1.0).

Exit codes: 0 success, 1 failure, 130 interrupt.

## Recipe: putting real people into a scene

The reliable sequence. Each step feeds the previous step's output back in, so the scene settles
once and only the people change.

```bash
IG=~/.claude/skills/local-image/imagegen.py
```

**0. Straighten every reference photo once.** Phone portraits carry EXIF orientation 6; ComfyUI
reads raw pixels and gets a face lying on its side.

```bash
python3 -c "from PIL import Image,ImageOps;i=ImageOps.exif_transpose(Image.open('ref.jpg')).convert('RGB');i.thumbnail((1400,1400));i.save('ref_up.jpg',quality=95)"
```

**1. Stage the scene empty.** Props, lighting and background all resolved, nobody in it. Say
"nobody sitting at the table" explicitly or it will populate the frame on its own. Keep this file
— it is reusable for any cast.

```bash
$IG gen "snapshot across an empty canteen table, cards dealt out, two cups, nobody sitting at the table, ..." -o A0-empty.png
```

**2. Add one person.** First image is the stage, second is the reference; refer to it as
"image 2". Name what should not move.

```bash
$IG edit A0-empty.png ref_luka_up.jpg \
  "add the young man from image 2 sitting at the left side of the table, leaning over his cards, same night lighting and grain as image 1, keep the table, cards, cups and the corridor behind exactly as they are" \
  -o A1.png
```

**3. Add the next person to that result.** Repeat per person.

```bash
$IG edit A1.png ref_mateja_up.jpg \
  "add the young man from image 2 sitting at the right side of the table facing the other player, keep everything else exactly as it is" \
  -o A2.png
```

Re-roll a bad pass with a different `--seed` rather than rewording; it is ~20 s a try. Judge a
likeness on clothing colour and build as much as the face — when those survive, the transfer
worked.

## Measured

| | time | peak VRAM |
|---|---|---|
| generate 1024² | ~16 s | 7.3 GiB of 8.0 (on an RTX 4060) |
| edit 1024² | ~22 s | 7.3 GiB of 8.0 |

Add ~9 s for server startup on the first call, plus weight loading on the first generation.
The server stays warm between calls — leave it up during a batch, then `stop` it. VRAM figures
are for an 8 GB card; a larger card has more headroom.

## Writing prompts for it

Photographic detail is what this model rewards: name the lens, the light, and the surface.
"candid photograph … 85mm f/1.4, golden hour, visible pores and freckles" lands; "a beautiful
photo of a woman" does not. For edits, give one concrete instruction naming the target
("remove the white coffee cup from the counter"), and add "keep everything else unchanged"
when the edit should be local.

## What it is good at, and what it is not

Verified over 43 benchmark runs against five competing models:

- **Strong:** preserving a subject's identity through an edit (freckles, moles and skin
  texture survive), object insertion and removal, background replacement, spelling short text
  in-image, hands.
- **Weaker:** it is a 4B model at Q8. Very long text in-image, dense crowds, and fine typography
  will still break down.
- **Unreliable:** assigning two different reference people to two positions in one pass.
- **Cannot:** inpaint from a mask, upscale, or do ControlNet — this is prompt-driven editing only.

## Layout and configuration

`imagegen.py` resolves its paths from `~/.config/local-image/config.json` (written by
`install.py`), with per-run environment overrides:

| | |
|---|---|
| script | `~/.claude/skills/local-image/imagegen.py` |
| ComfyUI + venv | `config.comfy_dir` / `LOCAL_IMAGE_COMFY_DIR` |
| weights (~12 GB) | `config.models_dir` / `LOCAL_IMAGE_MODELS_DIR` (holds `diffusion_models/`, `text_encoders/`, `vae/`) |
| inputs and outputs | `config.io_dir` / `LOCAL_IMAGE_IO_DIR` |

On a disk-constrained box, install with `--models-dir` pointing at a roomy volume — the weights
plus venv are ~20 GB. Set `COMFY_URL` to drive a ComfyUI server already running elsewhere instead
of launching a local one.

## Note on editing

ComfyUI silently prunes any graph branch that is not an ancestor of an output node. A
mis-wired reference image therefore does not error — it quietly produces a brand-new image
that ignores your input and looks like a success. The script asserts the reference is
genuinely connected before submitting; if you change the graph, keep that check.
