#!/usr/bin/env python3
"""Cache the latents of a frozen tokenizer for the train split.

    python tools/cache_latents.py --dataset humanml3d --tokenizer salad

Every captioned clip of at least ``min_motion_len`` frames is encoded once, clips above
``max_motion_length`` frames are cut to their first frames. Continuous tokenizers give their posterior
mean, discrete ones their codebook embeddings times ``latent_scale``. One caption per clip is drawn with
a fixed seed, ignoring time tags, so that all tokenizers get the same captions.

Writes ``${output_root}/latents/<dataset>[_<variant>]_<tokenizer>[_<ablation>]_train.pt``.
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import random
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import numpy as np
import torch

from models import add_root_args, load_experiment, roots
from models.tokenizers.common import build_tokenizer
from models.tokenizers.fj_tok import ABLATIONS, ablation_overrides

DATASETS = {"humanml3d": "configs/datasets/humanml3d.yaml",
            "kit_ml": "configs/datasets/kit_ml.yaml",
            "motion_xpp": "configs/datasets/motion_xpp.yaml"}


def latent_tag(dataset, variant, tokenizer, ablation=None):
    return "_".join(filter(None, [dataset, variant, tokenizer, ablation]))


def latent_path(output_root, dataset, variant, tokenizer, ablation=None, split="train"):
    return osp.join(output_root, "latents",
                    f"{latent_tag(dataset, variant, tokenizer, ablation)}_{split}.pt")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--dataset-variant", default=None,
                    help="Motion-X++ only: 'body22' for the 22-joint body-only version")
    ap.add_argument("--tokenizer", required=True, help="a config in configs/tokenizers/")
    ap.add_argument("--ablation", default=None, choices=sorted(ABLATIONS))
    ap.add_argument("--tokenizer-ckpt", default=None,
                    help="required for tokenizers without a released checkpoint, such as FJ-Tok")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--max-n", type=int, default=0, help="cap the number of clips (0 = all)")
    ap.add_argument("--caption-seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="key=value")
    add_root_args(ap)
    args = ap.parse_args()

    rt = dict(data_root=args.data_root, output_root=args.output_root,
              reference_root=args.reference_root)
    cfg = load_experiment(f"configs/tokenizers/{args.tokenizer}.yaml",
                          dataset_path=DATASETS[args.dataset],
                          overrides=ablation_overrides(args.ablation) + args.set,
                          dataset_variant=args.dataset_variant, **rt)
    d = cfg.data
    rng = random.Random(args.caption_seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_tokenizer(cfg, ckpt=args.tokenizer_ckpt).to(device).eval()
    unit = int(d.unit_length)
    max_len = (int(d.max_motion_length) // unit) * unit
    t_max, n_groups, latent_dim = model.latent_shape(max_len)

    mean = np.load(osp.join(d.dataset_stats_dir, "Mean.npy"))
    std = np.load(osp.join(d.dataset_stats_dir, "Std.npy"))
    with open(getattr(d, f"{args.split}_split"), encoding="utf-8") as f:
        ids = [line.strip() for line in f if line.strip()]
    if args.max_n:
        ids = ids[: args.max_n]

    lats, masks, caps, skipped = [], [], [], 0
    for name in ids:
        mp, tp = osp.join(d.motion_dir, name + ".npy"), osp.join(d.text_dir, name + ".txt")
        if not (osp.exists(mp) and osp.exists(tp)):
            skipped += 1
            continue
        m = np.load(mp)
        with open(tp, encoding="utf-8") as f:
            lines = [line.split("#")[0].strip() for line in f if line.strip()]
        if m.ndim != 2 or m.shape[-1] != int(d.pose_dim) or len(m) < int(d.min_motion_len) or not lines:
            skipped += 1
            continue
        T = min((len(m) // unit) * unit, max_len)
        x = torch.from_numpy((m[:T] - mean) / std).float().unsqueeze(0).to(device)
        mu = model.encode(x, lengths=[T])[0].cpu()                     # [T', G, C]
        lat, mk = torch.zeros(t_max, n_groups, latent_dim), torch.zeros(t_max)
        lat[:len(mu)], mk[:len(mu)] = mu, 1
        lats.append(lat.half())
        masks.append(mk)
        caps.append(rng.choice(lines))

    assert lats, f"no clips encoded from {d.motion_dir}; check --data-root and the split file"
    out = latent_path(roots(**rt)["output_root"], args.dataset, args.dataset_variant,
                      args.tokenizer, args.ablation, args.split)
    os.makedirs(osp.dirname(out), exist_ok=True)
    stack, mask = torch.stack(lats), torch.stack(masks)
    torch.save({"latents": stack, "mask": mask, "captions": caps, "caption_seed": args.caption_seed,
                "tokenizer_cfg": cfg.tokenizer.to_dict()}, out)
    print(f"[cache_latents] {args.tokenizer}/{args.split}: {len(lats)} clips "
          f"({skipped} skipped), latents {tuple(stack.shape)} -> {out}")
    if model.is_discrete:                                 # latent_scale should give a deviation of 1
        factors = [1 / latent_std(stack, mask.bool(), groups) for groups in model.scale_groups]
        print("[cache_latents] latent_scale times " + ", ".join(f"{f:.5f}" for f in factors)
              + " would give a standard deviation of 1")
        if max(factors) > 2 or min(factors) < 0.5:
            print("[cache_latents] WARNING change latent_scale by this factor and run this script again")


def latent_std(latents, mask, groups):
    """Standard deviation of these latent groups without the channels that are only zero-padding."""
    n = total = squares = 0.0
    for g in groups:                                      # one at a time, MoGenTS latents are large
        z = latents[:, :, g][mask].float()
        z = z[:, z.abs().amax(dim=0) > 0]
        n, total = n + z.numel(), total + float(z.sum(dtype=torch.float64))
        squares += float(z.square().sum(dtype=torch.float64))
    return (squares / n - (total / n) ** 2) ** 0.5


if __name__ == "__main__":
    main()
