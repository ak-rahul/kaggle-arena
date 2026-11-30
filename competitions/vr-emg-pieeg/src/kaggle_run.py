"""Run a script from this folder as a private Kaggle kernel and fetch its outputs.

  uv run python kaggle_run.py push SCRIPT.py [--gpu] [--internet] [--after SLUG,...] [-- script args]
  uv run python kaggle_run.py watch SLUG [SLUG ...]
  uv run python kaggle_run.py fetch SLUG

`push` inlines common.py and features.py into the script (kernels can't import local modules)
and attaches the competition. --after attaches earlier kernels' outputs as inputs, named
without the `emg-` prefix (e.g. `--after prep` for the parquet cache).
Pushing a kernel runs code only; it never submits to the competition.

Gotchas:
- Only top-level `from common import ...` / `from features import ...` lines are stripped when
  inlining; keep those imports at the top of the script, never inside a function.
- The kernel slug is `emg-<first script argument>` with `_` turned into `-`; the first script
  argument is the run name. `watch` and `fetch` take that full slug, e.g. `emg-s-krr-csp`.
- A kernel can be attached with --after only once it has finished without error.
"""
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
KERNELS = SRC.parent / "data" / "kernels"
COMP = "vr-calibration-free-emg-challenge-pieeg"
PREFIX = "emg"


def user():
    out = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True).stdout
    return re.search(r"username:\s*(\S+)", out).group(1)


def push(script, gpu, internet, after, script_args):
    run = script_args[0] if script_args else Path(script).stem
    slug = f"{PREFIX}-{run}".replace("_", "-")
    folder = KERNELS / slug
    folder.mkdir(parents=True, exist_ok=True)
    strip = lambda t: re.sub(r"^from (common|features) import .*$", "", t, flags=re.M)
    parts = [f"# ---- {f} ----\n" + strip((SRC / f).read_text())
             for f in ("common.py", "features.py", script) if (SRC / f).exists() and f != script
             or f == script]
    argv = f"import sys\nsys.argv = [{script!r}] + {script_args!r}\n"
    (folder / f"{slug}.py").write_text(argv + "\n\n".join(parts))
    u = user()
    meta = {
        "id": f"{u}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
        "enable_internet": internet, "dataset_sources": [], "competition_sources": [COMP],
        "kernel_sources": [f"{u}/{PREFIX}-{a}" for a in after], "model_sources": [],
    }
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    subprocess.run(["kaggle", "kernels", "push", "-p", str(folder)], check=True)
    print("slug:", slug)


def fetch(slug):
    out = KERNELS / slug / "output"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", f"{user()}/{slug}", "-p", str(out), "-o"],
                   capture_output=True)
    lines = []
    for log in out.glob("*.log"):
        try:
            lines = [e["data"].rstrip() for e in json.loads(log.read_text())]
        except (ValueError, KeyError):
            lines = log.read_text().splitlines()
    return [l for l in lines if l.strip()]


def watch(slugs):
    """One line per status change; on finish, the RESULT lines or the error tail."""
    u, last, pending = user(), {}, set(slugs)
    while pending:
        for s in sorted(pending):
            r = subprocess.run(["kaggle", "kernels", "status", f"{u}/{s}"],
                               capture_output=True, text=True)
            m = re.search(r"KernelWorkerStatus\.(\w+)", r.stdout)
            st = m.group(1) if m else "QUERY_FAILED"
            if last.get(s) == st:
                continue
            last[s] = st
            if st == "COMPLETE":
                res = [l for l in fetch(s) if l.startswith("RESULT")]
                print(f"{s}: COMPLETE " + (" | ".join(res[-6:]) or "(no RESULT lines)"), flush=True)
                pending.discard(s)
            elif st in ("ERROR", "CANCEL_ACKNOWLEDGED"):
                print(f"{s}: {st} " + " | ".join(fetch(s)[-5:])[-700:], flush=True)
                pending.discard(s)
            else:
                print(f"{s}: {st}", flush=True)
        if pending:
            time.sleep(45)


def main():
    cmd = sys.argv[1]
    if cmd == "push":
        script, rest = sys.argv[2], sys.argv[3:]
        cut = rest.index("--") if "--" in rest else len(rest)
        opts = rest[:cut]
        after = opts[opts.index("--after") + 1].split(",") if "--after" in opts else []
        push(script, "--gpu" in opts, "--internet" in opts, after, rest[cut + 1:])
    elif cmd == "watch":
        watch(sys.argv[2:])
    elif cmd == "fetch":
        print("\n".join(fetch(sys.argv[2])[-40:]))


if __name__ == "__main__":
    main()
