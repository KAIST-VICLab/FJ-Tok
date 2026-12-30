#!/usr/bin/env python3
"""Tokenizer swap on SALAD (Table 4): its official generator and recipe with either tokenizer.

    python studies/swap_salad.py --tokenizer native
    python studies/swap_salad.py --tokenizer fj_tok --tokenizer-ckpt <FJ-Tok checkpoint>
    python studies/swap_salad.py --tokenizer fj_tok --test

Runs SALAD's own train_denoiser.py, or test_denoiser.py with ``--test``, inside its repository, which must
be set up for HumanML3D as described there. Other arguments are passed on to that script. FJ-Tok needs
no adapter: it has the normalization and the latent shape of SALAD's tokenizer.
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import torch

from models import PACKAGE_ROOT, add_root_args, load_config, load_experiment
from models.tokenizers.common import load_checkpoint
from studies.swap_common import resolve_entry, run_official

#: the options that SALAD reads from the opt.txt of a VAE, and that of FGE
VAE_OPTIONS = ("latent_dim", "n_layers", "n_extra_layers", "kernel_size", "norm", "activation",
               "dropout", "refine_layers")


def write_vae_run(folder, name, ckpt, tokenizer_cfg):
    """Store an FJ-Tok checkpoint in the layout of SALAD's VAE runs."""
    state = {k[len("vae."):]: v for k, v in load_checkpoint(ckpt).items()}
    os.makedirs(osp.join(folder, "model"), exist_ok=True)
    torch.save({"vae": state}, osp.join(folder, "model", "net_best_fid.tar"))
    with open(osp.join(folder, "opt.txt"), "w", encoding="utf-8") as f:
        f.write(f"checkpoints_dir: ./checkpoints\ndataset_name: t2m\nname: {name}\n")
        f.writelines(f"{k}: {getattr(tokenizer_cfg, k)}\n" for k in VAE_OPTIONS)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, choices=["native", "fj_tok"])
    ap.add_argument("--tokenizer-ckpt", default=None, help="FJ-Tok checkpoint, needed once")
    ap.add_argument("--name", default=None, help="run name inside the SALAD repository")
    ap.add_argument("--test", action="store_true", help="evaluate the trained generator")
    ap.add_argument("--print-only", action="store_true", help="print the command, run nothing")
    add_root_args(ap)
    args, extra = ap.parse_known_args()
    if args.tokenizer_ckpt and args.tokenizer != "fj_tok":
        ap.error("--tokenizer-ckpt is only for --tokenizer fj_tok")

    rt = dict(data_root=args.data_root, output_root=args.output_root,
              reference_root=args.reference_root)
    swap = load_config("configs/swap/salad_fjtok.yaml", **rt).swap
    entry = swap.entry.test if args.test else swap.entry.train
    resolve_entry(swap.repo, entry)
    vae_name = getattr(swap.vae_name, args.tokenizer)

    folder = osp.join(swap.repo, "checkpoints", "t2m", vae_name)
    if args.tokenizer_ckpt and not args.print_only:
        cfg = load_experiment("configs/tokenizers/fj_tok.yaml",
                              dataset_path="configs/datasets/humanml3d.yaml", **rt)
        write_vae_run(folder, vae_name, args.tokenizer_ckpt, cfg.tokenizer)
    elif not osp.isdir(folder) and not args.print_only:
        ap.error(f"{folder} not found; " + ("pass --tokenizer-ckpt" if args.tokenizer == "fj_tok"
                                            else "download the released SALAD weights"))

    cmd = [sys.executable, entry, "--name", args.name or f"swap_{args.tokenizer}_hml",
           "--dataset_name", "t2m", "--vae_name", vae_name] + extra
    if args.tokenizer == "fj_tok":
        cmd.insert(1, osp.join(PACKAGE_ROOT, "studies", "salad_fj_tok.py"))
    run_official(cmd, swap.repo, args.print_only)


if __name__ == "__main__":
    main()
