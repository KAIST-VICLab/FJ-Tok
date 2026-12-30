#!/usr/bin/env python3
"""Train a generator of the controlled study from scratch on the cached latents of one tokenizer.

    python train_generator.py --dataset humanml3d --tokenizer salad --generator dit

``configs/controlled/{dit,mmdit}.yaml`` is the same for every tokenizer. A checkpoint is written every
2,500 steps to ``${output_root}/generators/<dataset>[_<variant>]_<tokenizer>[_<ablation>]_<generator>/``.
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

import torch

from models import add_root_args, load_experiment, roots
from models.generators import FrozenCLIP, build_generator
from models.tokenizers.fj_tok import ABLATIONS
from studies.controlled import GeneratorTrainer, LatentCorpus
from tools.cache_latents import DATASETS, latent_path, latent_tag


def generator_dir(output_root, dataset, variant, tokenizer, ablation, generator):
    return osp.join(output_root, "generators",
                    f"{latent_tag(dataset, variant, tokenizer, ablation)}_{generator}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--dataset-variant", default=None)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ablation", default=None, choices=sorted(ABLATIONS))
    ap.add_argument("--generator", required=True, choices=["dit", "mmdit"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="key=value")
    add_root_args(ap)
    args = ap.parse_args()
    rt = dict(data_root=args.data_root, output_root=args.output_root,
              reference_root=args.reference_root)

    cfg = load_experiment(f"configs/controlled/{args.generator}.yaml",
                          dataset_path=DATASETS[args.dataset], overrides=args.set,
                          dataset_variant=args.dataset_variant, **rt)

    out_root = roots(**rt)["output_root"]
    lat = latent_path(out_root, args.dataset, args.dataset_variant, args.tokenizer, args.ablation)
    assert osp.exists(lat), f"cached latents not found at {lat}; run tools/cache_latents.py first"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(int(cfg.train.seed))
    corpus = LatentCorpus(lat, device)
    gen = build_generator(cfg, corpus.latent_shape())
    text_enc = FrozenCLIP(cfg.text.encoder, int(cfg.text.max_len)).to(device)

    n = sum(p.numel() for p in gen.parameters())
    print(f"[train_generator] {args.generator} on {args.tokenizer}: {corpus.N} latents "
          f"{corpus.latent_shape()}; generator {n / 1e6:.2f}M parameters", flush=True)

    out_dir = generator_dir(out_root, args.dataset, args.dataset_variant, args.tokenizer,
                            args.ablation, args.generator)
    os.makedirs(out_dir, exist_ok=True)
    GeneratorTrainer(gen, text_enc, cfg, out_dir, device).train(corpus, resume=args.resume)


if __name__ == "__main__":
    main()
