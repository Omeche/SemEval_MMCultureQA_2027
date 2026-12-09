"""Download MMCultureQA rows and media and unpack them where the rows expect them.

Adapted from the organisers' starter kit, extended to the non-MENA regions: their
image archives are per language (images_<region>_<lang>_<split>.zip) rather than
shared (images_mena_<split>.zip).

    python download_data.py --tracks sw --splits dev devtest --root /tmp/mmcqa
    python download_data.py --task qa --tracks sw --splits train --root /tmp/mmcqa

Afterwards <root> holds rows/*.parquet, images/<id>.jpg and audio/<lang>/<id>.wav,
and os.path.join(root, row["image"]) points at the file.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from common import REGION_OF, REPO

SPLITS = ["train", "dev", "devtest"]


def fetch(path_in_repo):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, path_in_repo, repo_type="dataset"))


def unzip(archive, root):
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        new = [n for n in names if not (root / n).exists()]
        for name in new:
            zf.extract(name, root)
    print(f"  {archive.name}: {len(names)} files ({len(new)} new)")


def image_archive(track, split):
    region = REGION_OF[track]
    return f"images_mena_{split}.zip" if region == "mena" else f"images_{region}_{track}_{split}.zip"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="both", choices=["qa", "sqa", "both"])
    p.add_argument("--tracks", nargs="+", default=["sw"], choices=list(REGION_OF))
    p.add_argument("--splits", nargs="+", default=["dev"], choices=SPLITS)
    p.add_argument("--root", type=Path, default=Path("/tmp/mmcqa"))
    p.add_argument("--no-media", action="store_true", help="rows only")
    args = p.parse_args()
    tasks = ["qa", "sqa"] if args.task == "both" else [args.task]
    (args.root / "rows").mkdir(parents=True, exist_ok=True)

    import pyarrow.parquet as pq
    rows_by_file = {}
    for task in tasks:
        for split in args.splits:
            for track in args.tracks:
                region = REGION_OF[track]
                local = args.root / "rows" / f"{task}_{region}_{split}_{track}.parquet"
                if not local.exists():
                    local.write_bytes(fetch(f"{task}/{region}/{split}_{track}.parquet").read_bytes())
                rows_by_file[local] = pq.read_table(local).to_pylist()
                print(f"{local.name}: {len(rows_by_file[local])} rows")

    if args.no_media:
        return
    for split in args.splits:
        for name in sorted({image_archive(t, split) for t in args.tracks}):
            unzip(fetch(f"archives/{name}"), args.root)
        if "sqa" in tasks:
            for track in args.tracks:
                unzip(fetch(f"archives/audio_{REGION_OF[track]}_{track}_{split}.zip"), args.root)

    for local, rows in rows_by_file.items():
        missing = [r[k] for r in rows for k in ("image", "audio") if k in r and not (args.root / r[k]).is_file()]
        print(f"{local.name}: " + ("all files present" if not missing
                                   else f"{len(missing)} files missing, e.g. {missing[0]}"))


if __name__ == "__main__":
    main()
