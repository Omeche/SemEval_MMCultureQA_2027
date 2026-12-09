"""Copy the output files of a Kaggle notebook to this computer.

Kaggle only keeps the outputs of a notebook *version*, so click "Save Version" in the
notebook first; files from an interactive session that was never saved are gone.

Setup, once:
    pip install kaggle
    Kaggle -> Settings -> API -> "Create New Token", which downloads kaggle.json.
    Put it in ~/.kaggle/kaggle.json (Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json).

Usage:
    python tools/fetch_kaggle_outputs.py https://www.kaggle.com/code/<user>/<notebook>
    python tools/fetch_kaggle_outputs.py <user>/<notebook> --dest outputs --all

By default only the result files are kept (*.jsonl, *.zip, *.npy, *.csv, *.png);
--all keeps everything, logs included.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

KEEP = {".jsonl", ".zip", ".npy", ".csv", ".png"}


def notebook_ref(text):
    m = re.search(r"kaggle\.com/code/([^/]+)/([^/?#]+)", text)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    if re.fullmatch(r"[\w.-]+/[\w.-]+", text):
        return text
    sys.exit(f"Can't read a notebook from {text!r}; pass its URL or <user>/<notebook-slug>.")


def main():
    ap = argparse.ArgumentParser(description="Download a Kaggle notebook's saved outputs.")
    ap.add_argument("notebook", help="notebook URL or <user>/<slug>")
    ap.add_argument("--dest", type=Path, default=Path("outputs"))
    ap.add_argument("--all", action="store_true", help="keep every file, not just results")
    args = ap.parse_args()

    if shutil.which("kaggle") is None:
        sys.exit("The kaggle command isn't installed: pip install kaggle")
    ref = notebook_ref(args.notebook)

    with tempfile.TemporaryDirectory() as tmp:
        print(f"downloading outputs of {ref} ...")
        run = subprocess.run(["kaggle", "kernels", "output", ref, "-p", tmp],
                             capture_output=True, text=True)
        if run.returncode != 0:
            msg = (run.stderr or run.stdout).strip()
            if "401" in msg or "credentials" in msg.lower():
                msg += "\n-> check ~/.kaggle/kaggle.json (Kaggle Settings -> API -> Create New Token)"
            if "404" in msg:
                msg += "\n-> check the notebook name, and that it has a saved version"
            sys.exit(msg)

        args.dest.mkdir(parents=True, exist_ok=True)
        kept = skipped = 0
        for f in Path(tmp).rglob("*"):
            if not f.is_file():
                continue
            if args.all or f.suffix in KEEP:
                target = args.dest / f.relative_to(tmp)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
                kept += 1
            else:
                skipped += 1

    print(f"saved {kept} files to {args.dest.resolve()}"
          + (f" (skipped {skipped} others; use --all to keep them)" if skipped else ""))
    for f in sorted(args.dest.rglob("*.jsonl"))[:40]:
        lines = sum(1 for line in f.open(encoding="utf-8") if line.strip())
        print(f"  {f.relative_to(args.dest)}  ({lines} lines)")


if __name__ == "__main__":
    main()
