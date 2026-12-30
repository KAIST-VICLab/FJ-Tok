"""Controlled study: one frozen tokenizer, one shared generator, everything else held fixed.

    1. tools/cache_latents.py    encode the train split once with the frozen tokenizer
    2. train_generator.py        train DiT or MMDiT from scratch on those latents
    3. evaluate.py               select one of the 40 checkpoints and evaluate it with 3 seeds

``python studies/controlled.py --dataset humanml3d --tokenizer salad --generator dit`` runs the three
in order. This module also holds the datasets and training loops of the entry points.
"""
from __future__ import annotations

import os.path as osp
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PACKAGE_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from models.generators import FlowMatching
from models.tokenizers.common import bridge_from_cfg


# --- tokenizer training ------------------------------------------------------

class MotionWindowDataset(Dataset):
    """Fixed-length crops for tokenizer training, indexed as in the ``MotionDataset`` of MoMask: one item
    per window start in the whole split. Normalized with the statistics the tokenizer is trained with."""

    def __init__(self, cfg, split="train"):
        d = cfg.data
        self.window = int(d.window_size)
        bridge = bridge_from_cfg(cfg)
        self.mean, self.std = bridge.mean_t.numpy(), bridge.std_t.numpy()
        with open(getattr(d, f"{split}_split"), encoding="utf-8") as f:
            ids = [line.strip() for line in f if line.strip()]
        self.data, lengths, skipped = [], [], 0
        for name in ids:
            path = osp.join(d.motion_dir, name + ".npy")
            if not osp.exists(path):
                skipped += 1
                continue
            m = np.load(path)
            if m.ndim != 2 or m.shape[-1] != int(d.pose_dim) or m.shape[0] < self.window:
                skipped += 1
                continue
            lengths.append(m.shape[0] - self.window)
            self.data.append(m)
        assert self.data, f"no usable motions found under {d.motion_dir} for split '{split}'"
        self.cumsum = np.cumsum([0] + lengths)
        print(f"[data] {split}: {len(self.data)} motions, {self.cumsum[-1]} snippets "
              f"({skipped} skipped)", flush=True)

    def __len__(self):
        return int(self.cumsum[-1])

    def __getitem__(self, item):
        if item != 0:
            clip = int(np.searchsorted(self.cumsum, item)) - 1
            start = item - self.cumsum[clip] - 1
        else:
            clip, start = 0, 0
        m = self.data[clip][start:start + self.window]
        return ((m - self.mean) / self.std).astype(np.float32)


def build_motion_loader(cfg, split="train", batch_size=256, num_workers=4, shuffle=True):
    return DataLoader(MotionWindowDataset(cfg, split), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=True)


class TokenizerTrainer:
    """Tokenizer training with the recipe of SALAD::

        loss = SmoothL1(pred, motion)
             + lambda_vel * SmoothL1(pred_vel, vel)
             + lambda_pos * SmoothL1(pred_ric, ric)
             + lambda_kl  * KL

    AdamW with a linear warm-up and MultiStepLR, stepped every iteration. After each epoch the
    reconstruction FID on the validation split is computed, and the best weights are kept.
    """

    def __init__(self, model, cfg, out_dir, device="cuda"):
        self.model = model.to(device)
        self.cfg = cfg
        self.tr = cfg.tokenizer.train
        self.out_dir = out_dir
        self.device = device
        self.J = int(cfg.data.joints_num)
        self.criterion = nn.SmoothL1Loss()
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=float(self.tr.lr),
                                       betas=(0.9, 0.99),
                                       weight_decay=float(self.tr.weight_decay))
        self.sched = torch.optim.lr_scheduler.MultiStepLR(
            self.optim, milestones=[int(m) for m in self.tr.milestones],
            gamma=float(self.tr.gamma))

    def _split(self, x):
        return torch.split(x, [4, 3 * (self.J - 1), 6 * (self.J - 1), 3 * self.J, 4], dim=-1)

    def step(self, motion):
        motion = motion.to(self.device, dtype=torch.float32)
        _, ric, _, vel, _ = self._split(motion)
        pred, loss_dict = self.model(motion)
        _, pred_ric, _, pred_vel, _ = self._split(pred)
        tk = self.cfg.tokenizer
        loss = (self.criterion(pred, motion)
                + float(tk.lambda_vel) * self.criterion(pred_vel, vel)
                + float(tk.lambda_pos) * self.criterion(pred_ric, ric)
                + float(tk.lambda_kl) * loss_dict["loss_kl"])
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        self.optim.step()
        return float(loss.detach())

    def train(self, loader, validate, resume=False):
        """``validate()`` returns the reconstruction FID of the current weights."""
        max_epoch = int(self.tr.max_epoch)
        max_steps = max_epoch * len(loader)
        warm = int(self.tr.warm_up_iter)
        lr = float(self.tr.lr)
        epoch, it, best_fid = 0, 0, float("inf")
        latest = osp.join(self.out_dir, "latest.pt")
        if resume and osp.exists(latest):
            ck = torch.load(latest, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ck["model"])
            self.optim.load_state_dict(ck["optim"])
            self.sched.load_state_dict(ck["scheduler"])
            epoch, it, best_fid = ck["epoch"], ck["step"], ck["best_fid"]
            torch.manual_seed(int(self.tr.seed) + epoch)
            print(f"[train_tokenizer] resumed at epoch {epoch}/{max_epoch}", flush=True)

        t0 = time.time()
        while epoch < max_epoch:
            self.model.train()
            for motion in loader:
                it += 1
                if it < warm:                                    # linear warm-up
                    for g in self.optim.param_groups:
                        g["lr"] = lr * (it + 1) / (warm + 1)
                loss = self.step(motion)
                if it >= warm:
                    self.sched.step()
                if it % int(self.tr.log_every) == 0:
                    print(f"[train_tokenizer step {it:>7}/{max_steps}] loss={loss:.4f} "
                          f"lr={self.optim.param_groups[0]['lr']:.2e} "
                          f"({time.time() - t0:.0f}s)", flush=True)
            epoch += 1
            self.model.eval()
            fid = validate()
            print(f"[train_tokenizer epoch {epoch}/{max_epoch}] validation rFID={fid:.4f}", flush=True)
            payload = {"model": self.model.state_dict(), "epoch": epoch,
                       "tokenizer_cfg": self.cfg.tokenizer.to_dict()}
            if fid < best_fid:
                best_fid = fid
                torch.save(payload, osp.join(self.out_dir, "net_best_fid.pt"))
            torch.save({**payload, "optim": self.optim.state_dict(), "scheduler": self.sched.state_dict(),
                        "step": it, "best_fid": best_fid}, latest)
        print(f"[train_tokenizer] done, best validation rFID={best_fid:.4f} -> "
              f"{self.out_dir}/net_best_fid.pt", flush=True)


# --- generator training ------------------------------------------------------

class LatentCorpus:
    """The latents written by ``tools/cache_latents.py``: padded latents ``[N, T'max, G, C]`` in half
    precision, a valid-frame mask ``[N, T'max]`` and one caption per clip."""

    def __init__(self, path, device):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self.latents = blob["latents"].to(device)
        self.mask = blob["mask"].to(device)
        self.captions = blob["captions"]
        self.N = self.latents.shape[0]

    def latent_shape(self):
        return tuple(self.latents.shape[1:])

    def sample(self, batch_size, generator=None):
        idx = torch.randint(0, self.N, (batch_size,), device=self.latents.device,
                            generator=generator)
        caps = [self.captions[int(i)] for i in idx]
        return self.latents[idx].float(), self.mask[idx], caps


class GeneratorTrainer:
    """Rectified-flow training of a generator on cached latents."""

    def __init__(self, gen, text_enc, cfg, out_dir, device="cuda"):
        self.gen = gen.to(device)
        self.text_enc = text_enc
        self.cfg = cfg
        self.out_dir = out_dir
        self.device = device
        self.tr = cfg.train
        self.optim = torch.optim.AdamW(self.gen.parameters(), lr=float(self.tr.learning_rate),
                                       weight_decay=float(self.tr.weight_decay))

    def save(self, step):
        payload = {"model": self.gen.state_dict(), "step": step,
                   "generator_cfg": self.cfg.generator.to_dict()}
        torch.save(payload, osp.join(self.out_dir, f"step_{step:06d}.pt"))
        torch.save({**payload, "optim": self.optim.state_dict()},
                   osp.join(self.out_dir, "latest.pt"))

    def train(self, corpus: LatentCorpus, resume=False):
        max_steps = int(self.tr.max_steps)
        drop = float(self.tr.text_dropout)
        bs = int(self.tr.batch_size)
        ckpt_every = int(self.tr.ckpt_every)
        start = 0
        latest = osp.join(self.out_dir, "latest.pt")
        if resume and osp.exists(latest):
            ck = torch.load(latest, map_location=self.device, weights_only=False)
            self.gen.load_state_dict(ck["model"])
            self.optim.load_state_dict(ck["optim"])
            start = ck["step"]
            print(f"[train_generator] resumed at step {start}/{max_steps}", flush=True)

        # seeded here, after the model was initialized, so that all tokenizers get the same batches
        seed = int(self.tr.seed) + start
        torch.manual_seed(seed)
        cgen = torch.Generator(device=self.device).manual_seed(seed)
        self.gen.train()
        t0 = time.time()
        for step in range(start + 1, max_steps + 1):
            z0, len_mask, caps = corpus.sample(bs, generator=cgen)
            tok, pooled, tmask = self.text_enc.encode(caps, device=self.device, drop=drop)
            loss = FlowMatching.loss(self.gen, z0, tok, pooled, tmask, len_mask)
            self.optim.zero_grad(set_to_none=True)
            loss.backward()
            self.optim.step()
            if step % int(self.tr.log_every) == 0:
                print(f"[train_generator step {step:>7}/{max_steps}] flow_loss={loss.item():.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if step % ckpt_every == 0 or step == max_steps:
                self.save(step)
        print(f"[train_generator] done -> {self.out_dir}", flush=True)


# --- the three-step driver ---------------------------------------------------

def _run(argv):
    print("\n$ " + " ".join(argv), flush=True)
    subprocess.run([sys.executable] + argv, cwd=PACKAGE_ROOT, check=True)


def main():
    import argparse

    from models import add_root_args, roots

    ap = argparse.ArgumentParser(description="run one cell of the controlled study end to end")
    ap.add_argument("--dataset", required=True,
                    choices=["humanml3d", "kit_ml", "motion_xpp"])
    ap.add_argument("--dataset-variant", default=None)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ablation", default=None)
    ap.add_argument("--generator", required=True, choices=["dit", "mmdit"])
    ap.add_argument("--tokenizer-ckpt", default=None,
                    help="required for tokenizers without a released checkpoint, such as FJ-Tok")
    ap.add_argument("--multimodality", action="store_true", help="also evaluate MModality")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="key=value")
    add_root_args(ap)
    args = ap.parse_args()

    common = ["--dataset", args.dataset, "--tokenizer", args.tokenizer]
    if args.dataset_variant:
        common += ["--dataset-variant", args.dataset_variant]
    if args.ablation:
        common += ["--ablation", args.ablation]
    for key, val in roots(data_root=args.data_root, output_root=args.output_root,
                          reference_root=args.reference_root).items():
        common += [f"--{key.replace('_', '-')}", val]
    tok_ckpt = ["--tokenizer-ckpt", osp.abspath(args.tokenizer_ckpt)] if args.tokenizer_ckpt else []

    known = ("tokenizer", "data", "generator", "text", "train", "sampling")
    if any(s.split(".")[0] not in known for s in args.set):
        ap.error(f"--set only takes keys that start with one of {', '.join(known)}")

    def overrides(*sections):
        """The ``--set`` arguments for these sections of the tokenizer, dataset and generator configs."""
        return ["--set"] + [s for s in args.set if s.split(".")[0] in sections]

    _run(["tools/cache_latents.py"] + common + tok_ckpt + overrides("tokenizer", "data"))
    _run(["train_generator.py"] + common + ["--generator", args.generator]
         + overrides("generator", "text", "train"))
    _run(["evaluate.py"] + common + tok_ckpt + ["--generator", args.generator, "--sweep"]
         + ["--multimodality"] * args.multimodality
         + overrides("tokenizer", "data", "generator", "text", "sampling"))


if __name__ == "__main__":
    main()
