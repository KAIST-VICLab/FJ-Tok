#!/usr/bin/env python3
"""Self-check of this repository on synthetic motion and random weights. Runs on a CPU in less than a minute.

    python tools/validate_package.py
    python tools/validate_package.py --only fge cjtconv

Checks that need an official repository are skipped if it is not in ``${reference_root}``.
"""
from __future__ import annotations

import argparse
import glob
import os.path as osp
import subprocess
import sys
import time

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import numpy as np
import torch

from models import (PACKAGE_ROOT, add_root_args, load_config, load_dataset_config, load_experiment,
                    roots)

DATASETS = {"humanml3d": ("configs/datasets/humanml3d.yaml", None),
            "kit_ml": ("configs/datasets/kit_ml.yaml", None),
            "motion_xpp": ("configs/datasets/motion_xpp.yaml", None),
            "motion_xpp_body22": ("configs/datasets/motion_xpp.yaml", "body22")}

#: Table 1: latent shape of every tokenizer on HumanML3D
LATENT_SHAPES = {
    "t2m_gpt": ("discrete", "T/4 x 1 x 512"),
    "momask": ("discrete", "T/4 x 1 x 512"),
    "parco": ("discrete", "T/4 x 6 x 128"),
    "mogents": ("discrete", "T/4 x 7 x 1024"),
    "mld": ("continuous", "1 x 1 x 256"),
    "salad": ("continuous", "T/4 x 7 x 32"),
    "motionhiflow": ("continuous", "T/4 x 6 x 16"),
    "fj_tok": ("continuous", "T/4 x 7 x 32"),
}
#: Tables 1 to 3: which tokenizers are compared on which dataset
COVERAGE = {
    "humanml3d": set(LATENT_SHAPES),
    "kit_ml": set(LATENT_SHAPES) - {"mld"},
    "motion_xpp_body22": set(LATENT_SHAPES) - {"mld"},
    "motion_xpp": {"t2m_gpt", "momask", "salad", "motionhiflow", "fj_tok"},
}
#: Table 5: tokenizer parameters of the ablations on HumanML3D, in millions
ABLATION_PARAMS = {"salad_baseline": 0.168, "fge_only": 0.158, "cjtconv_only": 0.180, "fj_tok": 0.170}

SCRIPTS = ["train_tokenizer.py", "train_generator.py", "evaluate.py", "tools/cache_latents.py",
           "tools/inspect_model.py", "studies/controlled.py", "studies/swap_salad.py",
           "studies/swap_motionhiflow.py", "data/prepare_humanml3d.py", "data/prepare_kit_ml.py",
           "data/prepare_motion_xpp.py"]


class Skip(Exception):
    pass


class Report:
    def __init__(self):
        self.counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}

    def add(self, name, status, detail=""):
        self.counts[status] += 1
        print(f"  [{status}] {name}" + (f" -- {detail}" if detail else ""), flush=True)


def check(rep, name):
    """Decorator that runs a function and reports PASS, SKIP (it raised ``Skip``) or FAIL. The function
    may return a detail to print."""
    def run(fn):
        try:
            rep.add(name, "PASS", fn() or "")
        except Skip as s:
            rep.add(name, "SKIP", str(s))
        except Exception as exc:
            rep.add(name, "FAIL", f"{type(exc).__name__}: {exc}")
    return run


def _require(rt, name):
    root = osp.join(roots(**rt)["reference_root"], name)
    if not osp.isdir(root):
        raise Skip(f"no official repository at {root} (see THIRD_PARTY.md)")


def _tokenizer_cfg(name, ds, rt, overrides=None):
    path, variant = DATASETS[ds]
    return load_experiment(f"configs/tokenizers/{name}.yaml", dataset_path=path,
                           dataset_variant=variant, overrides=overrides, **rt)


# --- checks ------------------------------------------------------------------

def check_configs(rep, rt):
    @check(rep, "configs: every file parses")
    def _():
        paths = glob.glob(osp.join(PACKAGE_ROOT, "configs", "**", "*.yaml"), recursive=True)
        for path in paths:
            load_config(path, **rt)
        return f"{len(paths)} files"

    @check(rep, "configs: latent type and shape as in Table 1")
    def _():
        for name, want in LATENT_SHAPES.items():
            cfg = load_config(f"configs/tokenizers/{name}.yaml", **rt)
            assert (cfg.latent_type, cfg.latent_shape) == want, (name, cfg.latent_type, cfg.latent_shape)

    @check(rep, "configs: every compared tokenizer resolves on its datasets, no other does")
    def _():
        for ds, names in COVERAGE.items():
            for name in LATENT_SHAPES:
                try:
                    cfg = _tokenizer_cfg(name, ds, rt)
                except AssertionError:
                    assert name not in names, f"{name} has no entry for {ds}"
                else:
                    assert name in names, f"{name} has an entry for {ds}"
                    assert cfg.data.name == ds
        return "  ".join(f"{ds}={len(v)}" for ds, v in COVERAGE.items())

    @check(rep, "configs: --set changes any existing key and rejects unknown ones")
    def _():
        cfg = _tokenizer_cfg("momask", "humanml3d", rt, ["tokenizer.latent_scale=0.5",
                                                         "data.eval.seeds=[1, 2]"])
        assert cfg.tokenizer.latent_scale == 0.5 and cfg.data.eval.seeds == [1, 2]
        try:
            _tokenizer_cfg("momask", "humanml3d", rt, ["tokenizer.latentscale=0.5"])
        except KeyError:
            return
        raise AssertionError("an unknown key was accepted")

    @check(rep, "configs: pose_dim agrees with the feature layout")
    def _():
        from models.tokenizers.fj_tok import pose_dim_for
        for path, variant in DATASETS.values():
            cfg = load_dataset_config(path, variant, **rt)
            assert int(cfg.pose_dim) == pose_dim_for(int(cfg.joints_num)), cfg.name

    @check(rep, "configs: the Motion-X++ splits have the sizes of Table S6 and share no clip")
    def _():
        from data.prepare_common import read_ids
        ids = [read_ids(osp.join(PACKAGE_ROOT, "data", "splits", f"motion_xpp_{split}.txt"))
               for split in ("train", "val", "test")]
        assert [len(x) for x in ids] == [18525, 1158, 3472] and len(set().union(*ids)) == 23155


def check_scripts(rep, rt):
    @check(rep, "scripts: --help works on every entry point")
    def _():
        runs = {s: subprocess.Popen([sys.executable, s, "--help"], cwd=PACKAGE_ROOT,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for s in SCRIPTS}
        for s, p in runs.items():
            out = p.communicate(timeout=300)[0].decode(errors="replace")
            assert p.returncode == 0, f"{s} --help exited {p.returncode}: {out.strip()[-300:]}"
        return f"{len(SCRIPTS)} scripts"


def check_fge(rep, rt):
    from models.tokenizers.fj_tok import FGE, FGEHead, feature_slices

    SKELETONS = {22: (7, 10, 8, 11), 21: (19, 20, 14, 15), 52: (7, 10, 8, 11)}

    @check(rep, "fge: pose vector layout (Eq. 1)")
    def _():
        for J, D in ((22, 263), (21, 251), (52, 623)):
            s = feature_slices(J)
            assert s["pose_dim"] == D and s["root"] == (0, 4) and s["contact"] == (D - 4, D)
            assert [s[g][1] - s[g][0] for g in ("ric", "rot", "vel")] == [3 * (J - 1), 6 * (J - 1), 3 * J]
        return "J=22/21/52 -> D=263/251/623"

    @check(rep, "fge: equals Eq. 2 and 3 written per joint")
    def _():
        for J, joints in SKELETONS.items():
            emb = FGE(8, J, joints).double()
            with torch.no_grad():
                for p in emb.parameters():
                    p.normal_(0, 0.3)
            mean, std = torch.rand(4).double(), torch.rand(4).double() + 0.1
            emb.set_contact_stats(mean, std)
            s = emb.slices
            x = torch.randn(2, 5, s["pose_dim"]).double()
            c = torch.randint(0, 2, (2, 5, 4)).double()                 # states in {0, 1}
            x[..., -4:] = (c - mean) / std
            stem = []
            for j in range(J):
                q = c[..., [joints.index(j)]] if j in joints else torch.zeros(2, 5, 1).double()
                vel = x[..., s["vel"][0] + 3 * j:s["vel"][0] + 3 * j + 3]
                h = emb.norm_vel(emb.phi_vel(torch.cat([vel, q], -1)))
                if j == 0:
                    h = h + emb.norm_root(emb.phi_root(x[..., :4]))
                else:
                    a, b = s["ric"][0] + 3 * (j - 1), s["rot"][0] + 6 * (j - 1)
                    h = h + emb.norm_ric(emb.phi_ric(x[..., a:a + 3])) \
                          + emb.norm_rot(emb.phi_rot(x[..., b:b + 6]))
                stem.append(h)
            want = emb.refine[0](torch.stack(stem, dim=2)).permute(0, 3, 1, 2)
            assert torch.allclose(emb(x), want, atol=1e-10), J

    @check(rep, "fge: contact states leave the head through a sigmoid")
    def _():
        for J, joints in SKELETONS.items():
            head = FGEHead(8, J, joints)
            mean, std = torch.rand(4), torch.rand(4) + 0.1
            head.set_contact_stats(mean, std)
            y = head(torch.randn(3, 8, 6, J))
            assert y.shape == (3, 6, feature_slices(J)["pose_dim"])
            c = y[..., -4:] * std + mean
            assert 0 <= c.min() and c.max() <= 1

    @check(rep, "fge: refinement layers start as the identity")
    def _():
        for layers in (1, 2):
            emb = FGE(8, 22, SKELETONS[22], refine_layers=layers)
            h = torch.randn(2, 5, 22, 8)
            for layer in emb.refine:
                assert torch.equal(layer(h), h)


def check_cjtconv(rep, rt):
    from models.tokenizers.fj_tok import CJTConv, ResCJTBlock, adjacency_from_edges

    def reference(conv, x):
        """Eq. 4 with explicit loops over t, j, d and k."""
        B, _, T, J = x.shape
        Ws, Wn, r, A = conv.w_self.weight, conv.w_nbr.weight, conv.w_self.padding[0], conv.adj
        y = x.new_zeros(B, Ws.shape[0], T, J)
        for t in range(T):
            for j in range(J):
                y[:, :, t, j] = conv.w_self.bias + conv.w_nbr.bias
                for d in range(-r, r + 1):
                    if 0 <= t + d < T:
                        y[:, :, t, j] += x[:, :, t + d, j] @ Ws[:, :, d + r, 0].t()
                        for k in range(J):
                            y[:, :, t, j] += A[j, k] * (x[:, :, t + d, k] @ Wn[:, :, d + r, 0].t())
        return y

    A = adjacency_from_edges([(0, 1), (1, 2), (0, 3)])

    @check(rep, "cjtconv: equals Eq. 4")
    @torch.no_grad()
    def _():
        for kernel in (3, 5):
            conv = CJTConv(3, 4, A, kernel=kernel).double()
            x = torch.randn(2, 3, 7, 4, dtype=torch.double)
            assert torch.allclose(conv(x), reference(conv, x), atol=1e-10), kernel
        return "kernels 3 and 5"

    @check(rep, "cjtconv: the adjacency is fixed and row-normalized")
    def _():
        conv = CJTConv(4, 4, A)
        assert "adj" in dict(conv.named_buffers()) and torch.allclose(conv.adj.sum(-1), torch.ones(4))

    @check(rep, "cjtconv: residual block forward and backward")
    def _():
        x = torch.randn(2, 8, 6, 4, requires_grad=True)
        ResCJTBlock(8, A)(x).sum().backward()
        assert torch.isfinite(x.grad).all()


def check_generators(rep, rt):
    from models.generators import FlowMatching, build_generator

    def build(arch, shape):
        cfg = load_experiment(f"configs/controlled/{arch}.yaml",
                              dataset_path="configs/datasets/humanml3d.yaml", **rt)
        return build_generator(cfg, shape)

    def text(B, L=77):
        return torch.randn(B, L, 512), torch.randn(B, 512), torch.ones(B, L)

    for arch in ("dit", "mmdit"):
        @check(rep, f"generators: {arch} forward and backward")
        def _(arch=arch):
            gen = build(arch, (16, 7, 32))
            FlowMatching.loss(gen, torch.randn(2, 16, 7, 32), *text(2), torch.ones(2, 16)).backward()
            assert all(torch.isfinite(p.grad).all() for p in gen.parameters() if p.grad is not None)
            return f"{sum(p.numel() for p in gen.parameters()) / 1e6:.2f}M parameters"

        @check(rep, f"generators: {arch} has the same size for all latent shapes")
        def _(arch=arch):
            sizes = set()
            for shape in ((49, 1, 512), (49, 6, 128), (49, 7, 1024), (49, 7, 32), (49, 6, 16)):
                gen = build(arch, shape)
                pos = gen.pos if arch == "dit" else gen.joint_pe
                sizes.add(sum(p.numel() for p in gen.parameters()) - pos.numel()
                          - sum(p.numel() for m in (gen.in_proj, gen.out) for p in m.parameters()))
            assert len(sizes) == 1, sizes
            return f"{sizes.pop() / 1e6:.2f}M parameters besides projections and positions"

        @check(rep, f"generators: {arch} ignores padded latent frames and text tokens")
        @torch.no_grad()
        def _(arch=arch):
            gen = build(arch, (8, 7, 32)).eval()
            for p in gen.parameters():                  # the output layers start at zero
                if p.abs().max() == 0:
                    p.normal_(0, 0.05)
            z, t, (tok, pooled, mask) = torch.randn(1, 8, 7, 32), torch.rand(1), text(1, 20)
            len_mask = torch.ones(1, 8)
            len_mask[0, 5:], mask[0, 9:] = 0, 0
            z2, tok2 = z.clone(), tok.clone()
            z2[0, 5:], tok2[0, 9:] = 50.0, 50.0
            a = gen(z, t, tok, pooled, mask, len_mask)[0, :5]
            b = gen(z2, t, tok2, pooled, mask, len_mask)[0, :5]
            c = gen(z[:, :5], t, tok[:, :9], pooled)[0]
            assert torch.allclose(a, b, atol=1e-4) and torch.allclose(a, c, atol=1e-4)
            assert not torch.allclose(a, gen(z2, t, tok2, pooled)[0, :5], atol=1e-4)


def check_skeleton(rep, rt):
    @check(rep, "skeleton: Motion-X++ adds the hands to the HumanML3D skeleton of SALAD")
    def _():
        from tools.inspect_model import build_architecture

        _require(rt, "SALAD")
        body, full = (build_architecture(_tokenizer_cfg("salad", ds, rt)).vae.conv_enc
                      for ds in ("humanml3d", "motion_xpp"))
        for depth, (n_out, n_in) in enumerate(((22, 52), (9, 22))):
            a, b = (enc.layers[depth][-1].skeleton_pool for enc in (body, full))
            assert b.shape == (n_out, n_in) and torch.equal(b[:len(a), :a.shape[1]], a), f"level {depth}"
            assert not b[:len(a), a.shape[1]:].any() and (b.sum(1) - 1).abs().max() < 1e-6, f"level {depth}"
        for a, b in zip(body.edge_list, full.edge_list):
            assert set(a) == {tuple(e) for e in b if max(e) <= max(map(max, a))}


def check_tokenizers(rep, rt):
    from tools.inspect_model import build_architecture

    REPO = {"salad": "SALAD", "fj_tok": "SALAD", "motionhiflow": "MotionHiFlow", "momask": "MoMask",
            "t2m_gpt": "T2M-GPT", "parco": "ParCo", "mogents": "mogents",
            "mld": "motion-latent-diffusion"}

    for name, (kind, want) in LATENT_SHAPES.items():
        @check(rep, f"tokenizers: {name} encodes to {want}")
        @torch.no_grad()
        def _(name=name, kind=kind, want=want):
            _require(rt, REPO[name])
            cfg = _tokenizer_cfg(name, "humanml3d", rt)
            for key in ("source_config", "source_train_config"):       # part of the released weights
                path = cfg.tokenizer.get(key)
                if path and not osp.isfile(path):
                    raise Skip(f"{path} not found")
            tok = build_architecture(cfg)
            assert tok.is_discrete == (kind == "discrete")
            x = torch.randn(1, 64, int(cfg.data.pose_dim))
            z = tok.encode(x, lengths=[64])
            y = tok.decode(z, lengths=[64])
            shape = tok.latent_shape(64)
            got = " x ".join(["T/4" if shape[0] == 16 else str(shape[0])] + [str(v) for v in shape[1:]])
            assert got == want and tuple(z.shape) == (1, *shape) and y.shape == x.shape, (got, y.shape)


def check_eval_stack(rep, rt):
    @check(rep, "eval_stack: the MoMask imports leave this package intact")
    def _():
        from evaluate import _eval_stack

        _require(rt, "MoMask")
        E = _eval_stack(_tokenizer_cfg("fj_tok", "humanml3d", rt))
        import models
        assert PACKAGE_ROOT in models.__file__, models.__file__
        assert "float" not in np.__dict__, "a NumPy alias leaked out of official_namespace"
        return ", ".join(k for k in vars(E.metrics) if k.startswith("calculate"))


def check_ablations(rep, rt):
    @check(rep, "ablations: sizes as in Table 5, every parameter is used")
    def _():
        from models.tokenizers.fj_tok import ablation_overrides
        from tools.inspect_model import build_architecture, count

        _require(rt, "SALAD")
        for name, size in ABLATION_PARAMS.items():
            cfg = _tokenizer_cfg("fj_tok", "humanml3d", rt, ablation_overrides(name))
            tok = build_architecture(cfg).train()
            assert round(count(tok) / 1e6, 3) == size, (name, count(tok))
            tok(torch.randn(2, int(cfg.data.window_size), int(cfg.data.pose_dim)))[0].sum().backward()
            unused = [n for n, p in tok.named_parameters() if p.requires_grad and p.grad is None]
            assert not unused, f"{name}: no gradient for {unused[:5]}"
        return "  ".join(f"{k}={v}M" for k, v in ABLATION_PARAMS.items())


GROUPS = {"configs": check_configs, "scripts": check_scripts, "fge": check_fge,
          "cjtconv": check_cjtconv, "generators": check_generators, "skeleton": check_skeleton,
          "tokenizers": check_tokenizers, "eval_stack": check_eval_stack,
          "ablations": check_ablations}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=list(GROUPS), choices=list(GROUPS))
    add_root_args(ap)
    args = ap.parse_args()
    rt = dict(data_root=args.data_root, output_root=args.output_root,
              reference_root=args.reference_root)
    rep, t0 = Report(), time.time()
    torch.manual_seed(0)
    for name in args.only:
        GROUPS[name](rep, rt)
    c = rep.counts
    print(f"{c['PASS']} passed, {c['FAIL']} failed, {c['SKIP']} skipped in {time.time() - t0:.0f}s")
    return 1 if c["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
