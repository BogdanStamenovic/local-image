#!/usr/bin/env python3
"""Remove what install.py created. By default it only stops the server and reports what
would be freed; the ~12 GB of weights and the venv are deleted only with --yes, because
re-downloading them is slow. The config file is always removed so a reinstall starts clean.

Exit codes: 0 (always, so ownbox's remove hook does not fail a checkout deletion).
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

CONFIG_PATH = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "local-image" / "config.json"


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def dir_size_gb(path: Path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = Path(root) / f
            if fp.is_file() and not fp.is_symlink():
                total += fp.stat().st_size
    return total / 1e9


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yes", action="store_true", help="actually delete the ComfyUI checkout, venv and weights")
    a = p.parse_args(argv)

    cfg = {}
    if CONFIG_PATH.is_file():
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cfg = {}

    subprocess.run(["pkill", "-f", "main[.]py --listen"], check=False)

    comfy = Path(cfg["comfy_dir"]).expanduser() if cfg.get("comfy_dir") else None
    models = Path(cfg["models_dir"]).expanduser() if cfg.get("models_dir") else None

    for label, path in (("ComfyUI + venv", comfy), ("weights", models)):
        if path and path.exists():
            log(f"{label}: {path}  (~{dir_size_gb(path):.1f} GB)")
    if not a.yes:
        log("dry run: pass --yes to delete the above. Config will be removed either way.")
    else:
        if comfy and comfy.exists():
            shutil.rmtree(comfy, ignore_errors=True)
            log(f"removed {comfy}")
        if models and models.exists():
            shutil.rmtree(models, ignore_errors=True)
            log(f"removed {models}")

    if CONFIG_PATH.exists():
        CONFIG_PATH.unlink()
        log(f"removed {CONFIG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
