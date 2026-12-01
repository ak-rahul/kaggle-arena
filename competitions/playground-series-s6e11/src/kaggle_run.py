"""Run an experiment script on Kaggle compute.

  uv run python kaggle_run.py push SCRIPT.py [--gpu] [-- script args...]
  uv run python kaggle_run.py status SLUG
  uv run python kaggle_run.py fetch SLUG
  uv run python kaggle_run.py watch SLUG [SLUG ...]

`push` inlines common.py, features.py and public.py into the script (kernels can't import
local modules), writes kernel-metadata.json and pushes a private kernel with the competition
and original dataset attached; stack.py also gets the public OOF libraries and the --own
kernels as sources. `fetch` downloads a kernel's /kaggle/working outputs into data/work/.
`watch` prints status changes and each run's OOF line when it finishes.
Pushing a kernel only runs code; it never submits to the competition.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
KERNELS = SRC.parent / "data" / "work" / "kernels"
USER = "trexxxx"
COMP = "playground-series-s6e11"
DATASETS = ["uditjain13/credit-card-fraud-detection-2026"]


def push(script, gpu, script_args):
    name = Path(script).stem
    run = script_args[0] if script_args else name  # first script arg is the run name
    slug = f"s6e11-{run}".replace("_", "-")
    folder = KERNELS / slug
    folder.mkdir(parents=True, exist_ok=True)  # keep output/ from earlier fetches

    strip = lambda t: re.sub(r"^from (common|features|public) import .*$", "", t, flags=re.M)
    parts = [f"# ---- {f} ----\n" + strip((SRC / f).read_text())
             for f in ("common.py", "features.py", "public.py", script)]
    argv = f"import sys\nsys.argv = [{name!r}] + {script_args!r}\n"
    (folder / f"{slug}.py").write_text(argv + "\n\n".join(parts))

    datasets, kernels = list(DATASETS), []
    if name == "stack":  # stacking needs the public libraries and our kernels' outputs
        sys.path.insert(0, str(SRC))
        from public import DATASETS as PUBLIC
        datasets += PUBLIC
        if "--own" in script_args:
            own = script_args[script_args.index("--own") + 1]
            kernels = [f"{USER}/{s}" for s in own.split(",") if s]
    meta = {
        "id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": gpu, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": datasets, "competition_sources": [COMP],
        "kernel_sources": kernels, "model_sources": [],
    }
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    subprocess.run(["kaggle", "kernels", "push", "-p", str(folder)], check=True)
    print("slug:", slug)


def main():
    cmd, arg = sys.argv[1], sys.argv[2]
    if cmd == "push":
        rest = sys.argv[3:]
        cut = rest.index("--") if "--" in rest else len(rest)
        push(arg, "--gpu" in rest[:cut], rest[cut + 1:])
    elif cmd == "status":
        subprocess.run(["kaggle", "kernels", "status", f"{USER}/{arg}"])
    elif cmd == "fetch":
        fetch(arg)
    elif cmd == "watch":
        watch(sys.argv[2:])


def fetch(slug):
    """Download outputs, copy .npy into data/work, return the log's key lines."""
    out = KERNELS / slug / "output"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", f"{USER}/{slug}", "-p", str(out)],
                   capture_output=True)
    for f in out.glob("*.npy"):
        shutil.copy(f, SRC.parent / "data" / "work" / f.name)
    lines = []
    for log in out.glob("*.log"):
        try:
            lines = [e["data"].rstrip() for e in json.loads(log.read_text())]
        except (ValueError, KeyError):
            lines = log.read_text().splitlines()
    return [l for l in lines if l.strip()]


def watch(slugs):
    """Print one line per status change; on finish print the OOF line or the error tail."""
    import time
    last, pending = {}, set(slugs)
    while pending:
        for s in sorted(pending):
            r = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{s}"],
                               capture_output=True, text=True)
            m = re.search(r"KernelWorkerStatus\.(\w+)", r.stdout)
            st = m.group(1) if m else "QUERY_FAILED"
            if last.get(s) != st:
                last[s] = st
                if st == "COMPLETE":
                    oof = [l for l in fetch(s) if "OOF" in l]
                    print(f"{s}: COMPLETE {oof[-1] if oof else '(no OOF line)'}", flush=True)
                elif st in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
                    tail = " | ".join(fetch(s)[-4:])
                    print(f"{s}: {st} {tail[-600:]}", flush=True)
                else:
                    print(f"{s}: {st}", flush=True)
            if st in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
                pending.discard(s)
        if pending:
            time.sleep(60)


if __name__ == "__main__":
    main()
