#!/usr/bin/env python3
"""Print the size of a tokenizer or generator, or of all four FJ-Tok ablations.

    python tools/inspect_model.py --all
    python tools/inspect_model.py --all --dataset kit_ml
    python tools/inspect_model.py --tokenizer salad
    python tools/inspect_model.py --generator dit --tokenizer salad

Tokenizer FLOPs are those of encoding and decoding one 196-frame motion, with two FLOPs per
multiply-accumulate. The linear upsampling in SALAD's decoder is counted as a product with its [T, 2T]
interpolation matrix. The parameters include the fixed skeleton matrices that SALAD stores as parameters.
"""
from __future__ import annotations

import argparse
import math
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import torch
from torch.utils.flop_counter import FlopCounterMode

from models import add_root_args, load_experiment
from models.tokenizers import common
from models.tokenizers.fj_tok import ABLATIONS, ablation_overrides
from tools.cache_latents import DATASETS


def count(module):
    return sum(p.numel() for p in module.parameters())


def flops(tok, num_frames, pose_dim):
    def upsample(input_shape, *args, out_shape=None, **kwargs):
        return 2 * math.prod(input_shape) * out_shape[-1]

    x, lengths = torch.randn(1, num_frames, pose_dim), [num_frames]
    with torch.no_grad(), FlopCounterMode(
            display=False, custom_mapping={torch.ops.aten.upsample_linear1d: upsample}) as counter:
        tok.decode(tok.encode(x, lengths), lengths)
    return counter.get_total_flops()


def build_architecture(cfg):
    """The tokenizer with random weights. Needs no statistics of the dataset."""
    saved = common.NormalizationBridge.from_dirs
    common.NormalizationBridge.from_dirs = classmethod(
        lambda cls, *a: cls.identity(int(cfg.data.pose_dim)))
    try:
        return common.build_tokenizer(cfg, random_weights=True).eval()
    finally:
        common.NormalizationBridge.from_dirs = saved


def slot_classes(tok):
    """Which class sits in the two swappable slots."""
    vae = tok.vae
    embed = type(vae.motion_enc).__name__
    conv = "none"
    for seq in vae.conv_enc.layers:
        for m in seq:
            name = type(m).__name__
            if "ResST" in name or "CJT" in name:
                conv = name
                break
        if conv != "none":
            break
    return embed, conv


def module_graph(model, max_depth=3):
    lines = []
    for name, mod in model.named_modules():
        if not name:
            continue
        depth = name.count(".")
        if depth >= max_depth:
            continue
        own = sum(p.numel() for p in mod.parameters(recurse=False))
        tot = count(mod)
        if tot == 0:
            continue
        lines.append(f"    {'  ' * depth}{name:<48s} {type(mod).__name__:<22s} "
                     f"{tot:>9,d}" + (f"  (own {own:,d})" if own else ""))
    return lines


def inspect_ablations(args, rt):
    rows = {}
    for name in ABLATIONS:
        cfg = load_experiment("configs/tokenizers/fj_tok.yaml", dataset_path=DATASETS[args.dataset],
                              overrides=ablation_overrides(name) + args.set,
                              dataset_variant=args.dataset_variant, **rt)
        rows[name] = build_architecture(cfg)
    T, D = int(cfg.data.max_motion_length), int(cfg.data.pose_dim)
    print(f"{cfg.data.name}, J={cfg.data.joints_num}, latent {rows['fj_tok'].latent_shape(T)}\n")
    header = f"{'variant':<16s} {'params':>10s} {'GFLOPs':>8s}   {'embed slot':<22s} conv slot"
    print(header + "\n" + "-" * len(header))
    for name, tok in rows.items():
        embed, conv = slot_classes(tok)
        print(f"{name:<16s} {count(tok):>10,d} {flops(tok, T, D) / 1e9:>8.3f}   {embed:<22s} {conv}")
    if args.verbose:
        for name, tok in rows.items():
            print(f"\nmodule graph: {name}\n" + "\n".join(module_graph(tok)))


def inspect_one(args, rt):
    cfg = load_experiment(f"configs/tokenizers/{args.tokenizer}.yaml",
                          dataset_path=DATASETS[args.dataset], overrides=args.set,
                          dataset_variant=args.dataset_variant, **rt)
    tok = build_architecture(cfg)
    T = int(cfg.data.max_motion_length)
    print(f"tokenizer {args.tokenizer}: {count(tok):,d} parameters, "
          f"{flops(tok, T, int(cfg.data.pose_dim)) / 1e9:.3f} GFLOPs, latent {tok.latent_shape(T)}, "
          f"{'discrete' if tok.is_discrete else 'continuous'}")
    if args.verbose:
        print("\n".join(module_graph(tok)))

    if args.generator:
        from models.generators import build_generator

        gcfg = load_experiment(f"configs/controlled/{args.generator}.yaml",
                               dataset_path=DATASETS[args.dataset],
                               dataset_variant=args.dataset_variant, **rt)
        gen = build_generator(gcfg, tok.latent_shape(T))
        total = count(gen)
        proj = count(gen.in_proj) + count(gen.out)
        pos = gen.pos.numel() if hasattr(gen, "pos") else gen.joint_pe.numel()
        print(f"generator {args.generator} on {args.tokenizer}: {total:,d} parameters, of which "
              f"{proj + pos:,d} depend on the latent shape (in/out projections, positions)")
        if args.verbose:
            print("\n".join(module_graph(gen, max_depth=2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="the four FJ-Tok ablation variants")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--generator", default=None, choices=["dit", "mmdit"])
    ap.add_argument("--dataset", default="humanml3d", choices=sorted(DATASETS))
    ap.add_argument("--dataset-variant", default=None)
    ap.add_argument("--verbose", action="store_true", help="print full module graphs")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="key=value")
    add_root_args(ap)
    args = ap.parse_args()
    rt = dict(data_root=args.data_root, output_root=args.output_root,
              reference_root=args.reference_root)
    if not (args.all or args.tokenizer):
        ap.error("give --all or --tokenizer")
    if args.all:
        inspect_ablations(args, rt)
    if args.tokenizer:
        inspect_one(args, rt)


if __name__ == "__main__":
    main()
