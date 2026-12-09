"""Find the most similar train images for every dev/devtest item (SigLIP embeddings).

Writes neighbours_<track>_<split>.jsonl with {"id", "neighbours", "sims"}; pass it to
the answer scripts with --image-neighbours so some of the worked examples come from
photos of the same kind of scene. Needs the train images on disk:
    python download_data.py --task qa --tracks sw --splits train --root /tmp/mmcqa
    python retrieve_images.py --splits dev devtest
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import load_rows


def embed(paths, model, processor, batch, device):
    import numpy as np
    import torch
    from PIL import Image
    out = []
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            f = model.get_image_features(pixel_values=inputs["pixel_values"].to(model.dtype))
        if not torch.is_tensor(f):       # recent transformers wrap the embeddings in an output object
            f = next(v for v in (getattr(f, "image_embeds", None), getattr(f, "pooler_output", None))
                     if v is not None)
        out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        if (i // batch) % 20 == 0:
            print(f"  {i + len(imgs)}/{len(paths)}", flush=True)
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", default="sw")
    p.add_argument("--splits", nargs="+", default=["dev"])
    p.add_argument("--media-root", type=Path, default=Path("/tmp/mmcqa"))
    p.add_argument("--model", default="google/siglip-so400m-patch14-384")
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--batch", type=int, default=32)
    args = p.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float16).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.model)

    train = [r for r in load_rows("qa", args.track, "train") if (args.media_root / r["image"]).is_file()]
    cache = Path(f"siglip_train_{args.track}.npy")
    if cache.exists() and len(np.load(cache)) == len(train):
        train_emb = np.load(cache)
    else:
        print(f"embedding {len(train)} train images")
        train_emb = embed([args.media_root / r["image"] for r in train], model, processor, args.batch, device)
        np.save(cache, train_emb)

    for split in args.splits:
        rows = load_rows("qa", args.track, split)
        print(f"embedding {len(rows)} {split} images")
        sims = embed([args.media_root / r["image"] for r in rows], model, processor, args.batch, device) @ train_emb.T
        out = Path(f"neighbours_{args.track}_{split}.jsonl")
        with out.open("w", encoding="utf-8") as fh:
            for r, row_sims in zip(rows, sims):
                top = row_sims.argsort()[::-1][:args.k]
                fh.write(json.dumps({"id": r["id"], "neighbours": [train[j]["id"] for j in top],
                                     "sims": [round(float(row_sims[j]), 4) for j in top]}) + "\n")
        near_dupes = int((sims.max(1) > 0.98).sum())
        print(f"wrote {out}: {near_dupes}/{len(rows)} items have a near-identical train image, "
              f"median top-1 similarity {np.median(sims.max(1)):.3f}")


if __name__ == "__main__":
    main()
