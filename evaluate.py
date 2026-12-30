#!/usr/bin/env python3
"""Evaluate a tokenizer, or a generator trained on its latents, on the test split.

    python evaluate.py --dataset humanml3d --tokenizer salad --reconstruction
    python evaluate.py --dataset humanml3d --tokenizer salad --generator dit --sweep --multimodality

``--reconstruction`` gives rFID and MPJPE. ``--sweep`` computes the gFID of every saved generator
checkpoint on the validation split and evaluates the best one on the test split: gFID, R-Precision,
MM-Dist and Diversity as mean and standard deviation over ``data.eval.seeds``, the last three also for
the real motions. ``--multimodality`` adds MModality. Results are written to ``${output_root}/results/``.

The evaluator networks, the metrics and the dataset class are those of Guo et al. (2022), imported from
the MoMask repository. 52-joint Motion-X++ uses the evaluator of OpenTMA.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import os.path as osp
import random
import sys
from contextlib import contextmanager
from types import SimpleNamespace

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset

from models import add_root_args, load_experiment, roots
from models.generators import FlowMatching, FrozenCLIP, build_generator
from models.tokenizers.common import build_tokenizer, official_namespace
from models.tokenizers.fj_tok import ABLATIONS, ablation_overrides
from tools.cache_latents import DATASETS, latent_tag
from train_generator import generator_dir


@contextmanager
def fixed_seed(seed):
    """Seed all random number generators and restore their state afterwards."""
    py, npy = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        yield
    random.setstate(py)
    np.random.set_state(npy)


# --- evaluators --------------------------------------------------------------

def _eval_stack(cfg):
    """Evaluator networks, dataset and metrics from the MoMask repository."""
    with official_namespace(cfg._roots["reference_root"], "MoMask"):
        from data import t2m_dataset                                            # official
        from models import t2m_eval_modules                                     # official
        from utils import metrics, motion_process, word_vectorizer              # official
    return SimpleNamespace(dataset=t2m_dataset, nets=t2m_eval_modules, metrics=metrics,
                           motion=motion_process, words=word_vectorizer)


class GuoEvaluator:
    """Text-motion evaluator of Guo et al. for HumanML3D, KIT-ML and 22-joint Motion-X++.

    Its dataset drops clips of 200 frames or more and treats time-tagged captions as separate clips.
    """

    def __init__(self, cfg, split, device):
        d = cfg.data
        self.E = _eval_stack(cfg)
        self.cfg, self.device = cfg, device
        self.max_len = int(d.max_motion_length)
        self.mean, self.std = (torch.from_numpy(np.load(osp.join(d.evaluator_stats_dir, n))).float()
                               for n in ("mean.npy", "std.npy"))
        self.std = self.std.clamp(min=1e-7)
        self.words = self.E.words.WordVectorizer(d.glove_dir, d.glove_vocab)
        self.dataset = self._dataset(getattr(d, f"{split}_split"))
        self.movement_encoder = self.E.nets.MovementConvEncoder(len(self.mean) - 4, 512, 512)
        self.motion_encoder = self.E.nets.MotionEncoderBiGRUCo(512, 1024, 512, device)
        self.text_encoder = self._text_encoder()
        ck = torch.load(d.evaluator_ckpt, map_location="cpu", weights_only=False)
        for name in ("movement_encoder", "motion_encoder", "text_encoder"):
            getattr(self, name).load_state_dict(ck[name])
            getattr(self, name).to(device).eval()

    def _dataset(self, split_file):
        return self.E.dataset.Text2MotionDatasetEval(self.cfg.data, self.mean.numpy(),
                                                     self.std.numpy(), split_file, self.words)

    def _text_encoder(self):
        return self.E.nets.TextEncoderBiGRUCo(300, len(self.E.words.POS_enumerator), 512, 512, self.device)

    def _raw(self, motion):
        return motion.float() * self.std + self.mean

    def _features(self, motion):
        return motion

    def batches(self, batch_size=None, shuffle=False, seed=0):
        """Text inputs, captions, and one motion [T, D] per clip without normalization and padding.
        Shuffled batches are always full."""
        loader = DataLoader(self.dataset, batch_size or int(self.cfg.data.eval.batch_size),
                            shuffle=shuffle, drop_last=shuffle, collate_fn=self.E.dataset.collate_fn,
                            generator=torch.Generator().manual_seed(seed))
        for words, pos, captions, sent_lens, motion, m_lens, _ in loader:
            motions = [m[:n] for m, n in zip(self._raw(motion), m_lens.tolist())]
            yield (words.float(), pos.float(), sent_lens), list(captions), motions

    @torch.no_grad()
    def embed_motion(self, motions):
        """Embeddings of motions [T, D] without normalization, zero-padded after normalization."""
        x = torch.zeros(len(motions), self.max_len, len(self.mean))
        for i, m in enumerate(motions):
            x[i, :len(m)] = (self._features(m.cpu()) - self.mean) / self.std
        m_lens = torch.tensor([len(m) for m in motions])
        order = torch.argsort(m_lens, descending=True)
        h = self.movement_encoder(x[order, :, :-4].to(self.device))
        h = self.motion_encoder(h, m_lens[order] // 4)
        return h[torch.argsort(order)].cpu().numpy()

    @torch.no_grad()
    def embed_text(self, text):
        words, pos, sent_lens = text
        return self.text_encoder(words.to(self.device), pos.to(self.device), sent_lens).cpu().numpy()


class WordTextEncoder(nn.Module):
    """Text encoder of OpenTMA. It has no part-of-speech input, otherwise it is that of Guo et al."""

    def __init__(self):
        super().__init__()
        self.input_emb = nn.Linear(300, 512)
        self.gru = nn.GRU(512, 512, batch_first=True, bidirectional=True)
        self.output_net = nn.Sequential(nn.Linear(1024, 512), nn.LayerNorm(512),
                                        nn.LeakyReLU(0.2, inplace=True), nn.Linear(512, 512))
        self.hidden = nn.Parameter(torch.randn(2, 1, 512))

    def forward(self, words, pos, sent_lens):
        x = pack_padded_sequence(self.input_emb(words), sent_lens.tolist(), batch_first=True)
        _, h = self.gru(x, self.hidden.repeat(1, len(words), 1))
        return self.output_net(torch.cat([h[0], h[1]], dim=-1))


class WholeBodyDataset(Dataset):
    """52-joint clips with their caption as word vectors. Longer clips are cut to their first
    ``max_motion_length`` frames, as in ``tools/cache_latents.py``."""

    def __init__(self, data, split_file, words):
        with open(split_file, encoding="utf-8") as f:
            self.names = [line.strip() for line in f if line.strip()]
        self.data, self.vectors = data, words.word2vec

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        d, name = self.data, self.names[i]
        with open(osp.join(d.text_dir, name + ".txt"), encoding="utf-8") as f:
            caption = f.readline().split("#")[0].strip()
        tokens = "".join(c if c.isalnum() else " " for c in caption.lower()).split()
        tokens = ["sos"] + tokens[:d.max_text_len] + ["eos"]
        padded = tokens + ["unk"] * (d.max_text_len + 2 - len(tokens))
        words = np.stack([self.vectors.get(t, self.vectors["unk"]) for t in padded])

        motion = np.load(osp.join(d.motion_dir, name + ".npy")).astype(np.float32)
        n = min(len(motion), d.max_motion_length) // d.unit_length * d.unit_length
        motion = np.pad(motion[:n], ((0, d.max_motion_length - n), (0, 0)))
        return words, 0, caption, len(tokens), motion, n, ""


class OpenTMAEvaluator(GuoEvaluator):
    """Evaluator for 52-joint Motion-X++. It only sees the root, RIC and velocity features."""

    def _dataset(self, split_file):
        return WholeBodyDataset(self.cfg.data, split_file, self.words)

    def _text_encoder(self):
        return WordTextEncoder()

    def _raw(self, motion):
        return motion

    def _features(self, motion):
        J = int(self.cfg.data.joints_num)
        vel = 4 + 9 * (J - 1)
        return torch.cat([motion[:, :4 + 3 * (J - 1)], motion[:, vel:vel + 3 * J]], dim=-1)


def build_evaluator(cfg, split, device):
    cls = OpenTMAEvaluator if cfg.data.dataset_name == "motionx" else GuoEvaluator
    return cls(cfg, split, device)


# --- metrics -----------------------------------------------------------------

def _dataset_stats(cfg, device):
    return [torch.from_numpy(np.load(osp.join(cfg.data.dataset_stats_dir, n))).float().to(device)
            for n in ("Mean.npy", "Std.npy")]


def _fid(metrics, real, fake):
    return float(metrics.calculate_frechet_distance(
        *metrics.calculate_activation_statistics(real), *metrics.calculate_activation_statistics(fake)))


@torch.no_grad()
def evaluate_reconstruction(ev, tokenizer):
    """rFID and MPJPE in mm. Each clip is encoded and decoded at its own length."""
    E, J = ev.E, int(ev.cfg.data.joints_num)
    mean, std = _dataset_stats(ev.cfg, ev.device)
    real, recon, error, n_poses = [], [], 0.0, 0
    with fixed_seed(0):
        for _, _, motions in ev.batches():
            out = []
            for m in motions:
                z = tokenizer.encode((m.to(ev.device)[None] - mean) / std, lengths=[len(m)])
                out.append((tokenizer.decode(z, lengths=[len(m)])[0] * std + mean).cpu())
            real.append(ev.embed_motion(motions))
            recon.append(ev.embed_motion(out))
            for a, b in zip(motions, out):
                error += float(E.metrics.calculate_mpjpe(E.motion.recover_from_ric(a, J),
                                                         E.motion.recover_from_ric(b, J)).sum())
                n_poses += len(a)
    return {"rFID": _fid(E.metrics, np.concatenate(real), np.concatenate(recon)),
            "MPJPE": error / n_poses * float(ev.cfg.data.mpjpe_to_mm)}


@torch.no_grad()
def generate(ev, tokenizer, gen, text_enc, sampling, captions, lengths):
    """One motion [T, D] without normalization per caption, with the given number of frames."""
    device = ev.device
    mean, std = _dataset_stats(ev.cfg, device)
    n_latent = [tokenizer.latent_shape(n)[0] for n in lengths]
    shape = (len(captions), max(n_latent), *tokenizer.latent_shape(max(lengths))[1:])
    len_mask = torch.arange(shape[1])[None] < torch.tensor(n_latent)[:, None]
    z = FlowMatching.sample(gen, shape, *text_enc.encode(captions, device),
                            *text_enc.encode([""] * len(captions), device),
                            len_mask=len_mask.to(device), steps=int(sampling.steps),
                            cfg=float(sampling.cfg_scale), device=device)
    # decoded one by one, so that nothing after the end of a clip affects it
    return [tokenizer.decode(z[i:i + 1, :t], lengths=[n])[0] * std + mean
            for i, (t, n) in enumerate(zip(n_latent, lengths))]


def evaluate_generation(ev, tokenizer, gen, text_enc, sampling, seed):
    """gFID, R-Precision, MM-Dist and Diversity for one sampling seed, the latter three also for the
    real motions."""
    M, times = ev.E.metrics, int(ev.cfg.data.eval.diversity_times)
    emb, hits, dist = ([], []), np.zeros((2, 3)), np.zeros(2)                # generated, real
    with fixed_seed(seed):
        for text, captions, motions in ev.batches(shuffle=True, seed=seed):
            out = generate(ev, tokenizer, gen, text_enc, sampling, captions, [len(m) for m in motions])
            t = ev.embed_text(text)
            for k, x in enumerate((out, motions)):
                emb[k].append(ev.embed_motion(x))
                hits[k] += M.calculate_R_precision(t, emb[k][-1], top_k=3, sum_all=True)
                dist[k] += M.euclidean_distance_matrix(t, emb[k][-1]).trace()
        fake, real = (np.concatenate(e) for e in emb)
        n, result = len(fake), {"gFID": _fid(M, real, fake)}
        for k, (prefix, x) in enumerate((("", fake), ("real ", real))):
            result.update({f"{prefix}R@{i + 1}": hits[k, i] / n for i in range(3)})
            result[f"{prefix}MM-Dist"] = dist[k] / n
            result[f"{prefix}Diversity"] = float(M.calculate_diversity(x, times if n > times else 100))
    return result


def evaluate_multimodality(ev, tokenizer, gen, text_enc, sampling):
    """MModality over ``mm_num_samples`` random captions with ``mm_num_repeats`` motions each."""
    p, acts = ev.cfg.data.eval, []
    with fixed_seed(int(p.mm_seed)):
        for _, captions, motions in ev.batches(batch_size=1, shuffle=True, seed=int(p.mm_seed)):
            out = generate(ev, tokenizer, gen, text_enc, sampling, captions * p.mm_num_repeats,
                           [len(motions[0])] * p.mm_num_repeats)
            acts.append(ev.embed_motion(out))
            if len(acts) == p.mm_num_samples:
                break
        return {"MModality": float(ev.E.metrics.calculate_multimodality(np.stack(acts), p.mm_num_times))}


# --- entry point -------------------------------------------------------------

def _write_csv(path, header, rows):
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"[evaluate] -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--dataset-variant", default=None)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ablation", default=None, choices=sorted(ABLATIONS))
    ap.add_argument("--tokenizer-ckpt", default=None,
                    help="required for tokenizers without a released checkpoint, such as FJ-Tok")
    ap.add_argument("--reconstruction", action="store_true")
    ap.add_argument("--split", default="test", choices=["val", "test"], help="for --reconstruction")
    ap.add_argument("--generator", default=None, choices=["dit", "mmdit"])
    ap.add_argument("--sweep", action="store_true",
                    help="select the generator checkpoint with the lowest validation gFID")
    ap.add_argument("--generator-ckpt", default=None, help="evaluate this checkpoint instead")
    ap.add_argument("--multimodality", action="store_true")
    ap.add_argument("--set", nargs="*", action="extend", default=[], metavar="key=value")
    add_root_args(ap)
    args = ap.parse_args()
    if not (args.reconstruction or args.generator):
        ap.error("give --reconstruction or --generator")
    if args.generator and args.sweep == bool(args.generator_ckpt):
        ap.error("--generator needs either --sweep or --generator-ckpt")

    rt = dict(data_root=args.data_root, output_root=args.output_root,
              reference_root=args.reference_root)
    ds = dict(dataset_path=DATASETS[args.dataset], dataset_variant=args.dataset_variant)
    gen_set = [s for s in args.set if s.split(".")[0] in ("generator", "text", "sampling")]
    tok_set = ablation_overrides(args.ablation) + [s for s in args.set if s not in gen_set]
    cfg = load_experiment(f"configs/tokenizers/{args.tokenizer}.yaml", overrides=tok_set, **ds, **rt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = build_tokenizer(cfg, ckpt=args.tokenizer_ckpt).to(device).eval()
    out_root = roots(**rt)["output_root"]
    out = osp.join(out_root, "results",
                   latent_tag(args.dataset, args.dataset_variant, args.tokenizer, args.ablation))

    if args.reconstruction:
        rows = list(evaluate_reconstruction(build_evaluator(cfg, args.split, device), tokenizer).items())
        for name, value in rows:
            print(f"{name:14s} {value:.4f}")
        suffix = "reconstruction" if args.split == "test" else f"reconstruction_{args.split}"
        _write_csv(f"{out}_{suffix}.csv", ["metric", "value"], rows)

    if args.generator:
        test = build_evaluator(cfg, "test", device)
        gcfg = load_experiment(f"configs/controlled/{args.generator}.yaml", overrides=gen_set, **ds, **rt)
        gen = build_generator(gcfg, tokenizer.latent_shape(int(cfg.data.max_motion_length))).to(device)
        gen.eval()
        text_enc = FrozenCLIP(gcfg.text.encoder, int(gcfg.text.max_len)).to(device)
        ckpt = args.generator_ckpt

        def load(path):
            gen.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])

        if args.sweep:
            folder = generator_dir(out_root, args.dataset, args.dataset_variant, args.tokenizer,
                                   args.ablation, args.generator)
            paths = sorted(glob.glob(osp.join(folder, "step_*.pt")))
            assert paths, f"no checkpoints in {folder}; run train_generator.py first"
            val, sweep = build_evaluator(cfg, "val", device), []
            for path in paths:
                load(path)
                m = evaluate_generation(val, tokenizer, gen, text_enc, gcfg.sampling, seed=0)
                sweep.append((osp.basename(path), m["gFID"]))
                print(f"{sweep[-1][0]}  validation gFID {m['gFID']:.4f}", flush=True)
            _write_csv(f"{out}_{args.generator}_sweep.csv", ["checkpoint", "gFID"], sweep)
            ckpt = osp.join(folder, min(sweep, key=lambda row: row[1])[0])

        print(f"[evaluate] generator checkpoint {ckpt}")
        load(ckpt)
        runs = [evaluate_generation(test, tokenizer, gen, text_enc, gcfg.sampling, seed=s)
                for s in cfg.data.eval.seeds]
        rows = [(k, np.mean([r[k] for r in runs]), np.std([r[k] for r in runs], ddof=1))
                for k in runs[0]]
        if args.multimodality:
            rows += [(k, v, "") for k, v in evaluate_multimodality(
                test, tokenizer, gen, text_enc, gcfg.sampling).items()]
        for name, value, dev in rows:
            print(f"{name:14s} {value:.4f}" + (f" +- {dev:.4f}" if dev != "" else ""))
        _write_csv(f"{out}_{args.generator}.csv", ["metric", "mean", "std"], rows)


if __name__ == "__main__":
    main()
