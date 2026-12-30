#!/usr/bin/env python3
"""Tokenizer swap on MotionHiFlow (Table 4): its official generator and recipe with either tokenizer.

    python studies/swap_motionhiflow.py --tokenizer native
    python tools/cache_latents.py --dataset humanml3d --tokenizer fj_tok --tokenizer-ckpt <FJ-Tok checkpoint>
    python studies/swap_motionhiflow.py --tokenizer fj_tok --tokenizer-ckpt <FJ-Tok checkpoint>

Runs MotionHiFlow's own train.py, or eval.py with ``--test``, inside its repository, which must be set up
for HumanML3D as described there. train.py also evaluates at the end. Other arguments are passed on as
Hydra overrides.

MotionHiFlow builds its VAE from the config.yaml of a run directory. For FJ-Tok, this script writes such
a directory: it names the adapter class of motionhiflow_adapter.py and contains the shift and scale that
standardize the latents, their mean and inverse standard deviation on the cached train split.
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import torch
import yaml

from models import add_root_args, load_config, roots
from models.tokenizers.common import load_checkpoint
from studies.swap_common import resolve_entry, run_official
from tools.cache_latents import latent_path


def write_vae_run(folder, ckpt, rt):
    """Store an FJ-Tok checkpoint in the layout of MotionHiFlow's VAE runs."""
    blob = torch.load(latent_path(rt["output_root"], "humanml3d", None, "fj_tok"), weights_only=False)
    z = blob["latents"].float()[blob["mask"].bool()]
    state = load_checkpoint(ckpt)
    os.makedirs(osp.join(folder, "checkpoints"), exist_ok=True)
    torch.save({"model": state}, osp.join(folder, "checkpoints", "net_best_fid.tar"))
    with open(osp.join(folder, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"_target_": "studies.motionhiflow_adapter.FJTokVAE", "roots": rt,
                        "scale_factor": 1 / float(z.std()), "shift_factor": float(z.mean())}, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, choices=["native", "fj_tok"])
    ap.add_argument("--tokenizer-ckpt", default=None, help="FJ-Tok checkpoint, needed once")
    ap.add_argument("--name", default=None, help="run name inside the MotionHiFlow repository")
    ap.add_argument("--test", action="store_true", help="evaluate the trained generator")
    ap.add_argument("--print-only", action="store_true", help="print the command, run nothing")
    add_root_args(ap)
    args, extra = ap.parse_known_args()
    if args.tokenizer_ckpt and args.tokenizer != "fj_tok":
        ap.error("--tokenizer-ckpt is only for --tokenizer fj_tok")

    rt = roots(data_root=args.data_root, output_root=args.output_root,
               reference_root=args.reference_root)
    swap = load_config("configs/swap/motionhiflow_fjtok.yaml", **rt).swap
    entry = swap.entry.test if args.test else swap.entry.train
    resolve_entry(swap.repo, entry)
    vae_run = getattr(swap.vae_run, args.tokenizer)

    folder = osp.join(swap.repo, "logs", vae_run)
    if args.tokenizer_ckpt and not args.print_only:
        write_vae_run(folder, args.tokenizer_ckpt, rt)
    elif not osp.isdir(folder) and not args.print_only:
        ap.error(f"{folder} not found; " + ("pass --tokenizer-ckpt" if args.tokenizer == "fj_tok"
                                            else "download the released MotionHiFlow weights"))

    cmd = [sys.executable, entry, f"name={args.name or f't2m_tmdit_{args.tokenizer}_swap'}",
           f"vae_model.name={vae_run}"] + swap.preset
    if args.tokenizer == "fj_tok":
        cmd += swap.fj_tok_overrides
    run_official(cmd + extra, swap.repo, args.print_only)


if __name__ == "__main__":
    main()
