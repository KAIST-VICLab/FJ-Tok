#!/usr/bin/env python3
"""Train FJ-Tok or one of its ablations with the official SALAD recipe.

    python train_tokenizer.py --dataset humanml3d --tokenizer fj_tok
    python train_tokenizer.py --dataset humanml3d --tokenizer fj_tok --ablation fge_only

The recipe is in ``configs/tokenizers/fj_tok.yaml``. The weights with the lowest reconstruction FID on
the validation split are saved as
``${output_root}/tokenizers/<dataset>[_<variant>]_<tokenizer>[_<ablation>]/net_best_fid.pt``.
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

import torch

from evaluate import build_evaluator, evaluate_reconstruction
from models import add_root_args, load_experiment, roots
from models.tokenizers.common import build_tokenizer
from models.tokenizers.fj_tok import ABLATIONS, ablation_overrides
from studies.controlled import TokenizerTrainer, build_motion_loader
from tools.cache_latents import DATASETS, latent_tag


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--dataset-variant", default=None,
                    help="Motion-X++ only: 'body22' for the 22-joint body-only version")
    ap.add_argument("--tokenizer", default="fj_tok",
                    help="a config in configs/tokenizers/ with arch fj_tok (default fj_tok)")
    ap.add_argument("--ablation", default=None, choices=sorted(ABLATIONS),
                    help="override the fge/cjtconv switches")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="resume from <out>/latest.pt if present")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="key=value",
                    help="dotted config overrides, e.g. tokenizer.train.max_epoch=1")
    add_root_args(ap)
    args = ap.parse_args()

    rt = dict(data_root=args.data_root, output_root=args.output_root,
              reference_root=args.reference_root)
    cfg = load_experiment(f"configs/tokenizers/{args.tokenizer}.yaml",
                          dataset_path=DATASETS[args.dataset],
                          overrides=ablation_overrides(args.ablation) + args.set,
                          dataset_variant=args.dataset_variant, **rt)
    assert cfg.tokenizer.arch == "fj_tok", (
        f"train_tokenizer.py trains FJ-Tok and its ablations; '{args.tokenizer}' has arch "
        f"'{cfg.tokenizer.arch}'. The other tokenizers are trained with their official code.")

    tag = latent_tag(args.dataset, args.dataset_variant, args.tokenizer, args.ablation)
    out_dir = osp.join(roots(**rt)["output_root"], "tokenizers", tag)
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(int(cfg.tokenizer.train.seed))
    model = build_tokenizer(cfg, random_weights=True).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"[train_tokenizer] {tag}: {n / 1e6:.4f}M parameters, "
          f"latent {model.latent_shape(cfg.data.window_size)}", flush=True)

    loader = build_motion_loader(cfg, split="train", batch_size=int(cfg.tokenizer.train.batch_size),
                                 num_workers=args.num_workers)
    evaluator = build_evaluator(cfg, "val", device)
    TokenizerTrainer(model, cfg, out_dir, device).train(
        loader, validate=lambda: evaluate_reconstruction(evaluator, model)["rFID"],
        resume=args.resume)


if __name__ == "__main__":
    main()
