"""Run an experiment script on Kaggle compute.

  uv run python kaggle_run.py push SCRIPT.py [--gpu | --tpu] [--internet] [--after SLUG,...]
                                         [--data OWNER/DATASET,...] [-- script args...]
  uv run python kaggle_run.py status SLUG
  uv run python kaggle_run.py fetch SLUG
  uv run python kaggle_run.py watch SLUG [SLUG ...]

`push` inlines common.py and features.py into the script (kernels can't import local
modules), writes kernel-metadata.json and pushes a private kernel named s6e12-<first script
arg> with the competition and original dataset attached. `fetch` downloads a kernel's outputs
into data/kernels/SLUG/output/. `watch` prints status changes and each run's OOF line when it
finishes. Pushing a kernel only runs code; it never submits to the competition.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
KERNELS = SRC.parent / "data" / "kernels"
USER = "trexxxx"
COMP = "playground-series-s6e12"
DATASETS = ["uditjain13/employee-attrition-and-hr-analytics-2026"]


def push(script, gpu, tpu, internet, after, data, script_args):
    name = Path(script).stem
    slug = f"s6e12-{script_args[0] if script_args else name}".replace("_", "-")
    folder = KERNELS / slug
    folder.mkdir(parents=True, exist_ok=True)  # keep output/ from earlier fetches

    parts = [f"import sys\nsys.argv = [{name!r}] + {script_args!r}"]
    for f in ("common.py", "features.py", script):
        text = re.sub(r"^from (common|features) import [^(\n]*$", "", (SRC / f).read_text(encoding="utf-8"), flags=re.M)
        assert not re.search(r"^from (common|features) import", text, flags=re.M), f"{f}: import must fit on one line"
        parts.append(f"# ---- {f} ----\n{text}")
    code = "\n\n".join(parts)
    compile(code, slug, "exec")  # catch syntax errors before pushing
    (folder / f"{slug}.py").write_text(code, encoding="utf-8")

    meta = {
        "id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": gpu, "enable_tpu": tpu, "enable_internet": internet,
        "dataset_sources": DATASETS + data, "competition_sources": [COMP],
        "kernel_sources": [a if "/" in a else f"{USER}/{a}" for a in after], "model_sources": [],
    }
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    if tpu:
        meta["machine_shape"] = "TpuV5E8"
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    subprocess.run(["kaggle", "kernels", "push", "-p", str(folder)], check=True)
    print("slug:", slug)


def status(slug):
    r = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{slug}"], capture_output=True, text=True)
    m = re.search(r"KernelWorkerStatus\.(\w+)", r.stdout)
    return m.group(1) if m else "QUERY_FAILED"


def fetch(slug):
    """Download a kernel's outputs and return its log lines."""
    out = KERNELS / slug / "output"
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", f"{USER}/{slug}", "-p", str(out)], capture_output=True)
    lines = []
    for log in out.glob("*.log"):
        text = log.read_text(encoding="utf-8", errors="replace")
        try:
            lines = "".join(e["data"] for e in json.loads(text)).splitlines()
        except (ValueError, KeyError):
            lines = text.splitlines()
    return [l for l in lines if l.strip()]


def watch(slugs):
    """Print one line per status change; on finish print the OOF line or the error tail."""
    last, pending = {}, set(slugs)
    while pending:
        for s in sorted(pending):
            st = status(s)
            if last.get(s) != st:
                last[s] = st
                tail = ""
                if st == "COMPLETE":
                    tail = next((l for l in reversed(fetch(s)) if "OOF" in l), "(no OOF line)")
                elif st == "ERROR" or st.startswith("CANCEL"):
                    tail = " | ".join(fetch(s)[-4:])[-600:]
                print(f"{s}: {st} {tail}", flush=True)
            if st in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
                pending.discard(s)
        if pending:
            time.sleep(60)


def main():
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "push":
        cut = rest.index("--") if "--" in rest else len(rest)
        opts = rest[:cut]
        after = opts[opts.index("--after") + 1].split(",") if "--after" in opts else []
        data = opts[opts.index("--data") + 1].split(",") if "--data" in opts else []
        push(rest[0], "--gpu" in opts, "--tpu" in opts, "--internet" in opts, after, data, rest[cut + 1:])
    elif cmd == "status":
        print(status(rest[0]))
    elif cmd == "fetch":
        print("\n".join(fetch(rest[0])))
    elif cmd == "watch":
        watch(rest)


if __name__ == "__main__":
    main()
