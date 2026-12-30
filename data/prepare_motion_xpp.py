#!/usr/bin/env python3
"""Stage the 52-joint whole-body and the 22-joint body-only version of Motion-X++.

    python data/prepare_motion_xpp.py --input-root <Motion-X++> --output-root <data root>

``<Motion-X++>`` is the release (https://huggingface.co/datasets/YuhongZhang/Motion-Xplusplus) with its
623-dimensional features and semantic captions. Both versions contain the clips of ``data/splits/``:

    <output-root>/motion-xpp/          52 joints, 623-d, captions as released
    <output-root>/motion-xpp-body22/   22 joints, 263-d, a slice of the same features

The evaluator of the 22-joint version needs captions in the HumanML3D format with part-of-speech tags.
They are written with spaCy, following the conventions of HumanML3D. The statistics are computed on the
train split, except for ``Mean.npy`` and ``Std.npy`` of the 52-joint version if the release has them.
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

import numpy as np

from data.prepare_common import POSE_DIM, check_output, expect_dirs, place, read_ids, summarize

SPLITS = ("train", "val", "test")
PACKAGE_SPLIT_DIR = osp.join(osp.dirname(osp.abspath(__file__)), "splits")

#: the root, RIC, rot, vel and contact features of the 22 body joints in the 623-d vector
BODY22_SLICES = ((0, 4), (4, 67), (157, 283), (463, 529), (619, 623))


def slice_body22(x):
    out = np.concatenate([x[:, a:b] for a, b in BODY22_SLICES], axis=1).astype(np.float32)
    assert out.shape[1] == POSE_DIM["motion_xpp_body22"], out.shape
    return out


def tag_caption(caption, nlp):
    """``caption#word/POS word/POS ...#0.0#0.0``, nouns and verbs as lemmas. Empty without any word."""
    caption = caption.replace("#", " ").strip()
    tokens = []
    for t in nlp(caption.lower().replace("-", "")):
        if t.text.isalpha():
            lemma = t.pos_ in ("NOUN", "VERB") and t.text != "left"
            tokens.append(f"{t.lemma_ if lemma else t.text}/{t.pos_}")
    return f"{caption}#{' '.join(tokens)}#0.0#0.0\n" if tokens else ""


class Welford:
    """Streaming mean/std over frames."""

    def __init__(self, dim):
        self.n = 0
        self.s = np.zeros(dim, dtype=np.float64)
        self.ss = np.zeros(dim, dtype=np.float64)

    def add(self, x):
        self.n += x.shape[0]
        self.s += x.sum(0, dtype=np.float64)
        self.ss += (x.astype(np.float64) ** 2).sum(0)

    def finish(self, eps=1e-8):
        mean = self.s / self.n
        var = np.maximum(self.ss / self.n - mean ** 2, 0.0)
        return mean.astype(np.float32), np.maximum(np.sqrt(var), eps).astype(np.float32)


def _write_text(path, text):
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-root", required=True)
    ap.add_argument("--output-root", required=True,
                    help="writes <output-root>/motion-xpp/ and <output-root>/motion-xpp-body22/")
    ap.add_argument("--min-length", type=int, default=40)
    ap.add_argument("--motion-subdir", default="motion/motion_generation/new_joint_vecs")
    ap.add_argument("--text-subdir", default="text/semantic_label")
    ap.add_argument("--split-dir", default=PACKAGE_SPLIT_DIR,
                    help="holds motion_xpp_{train,val,test}.txt (default: data/splits/)")
    ap.add_argument("--link", action="store_true",
                    help="symlink the 52-joint motions instead of copying them")
    args = ap.parse_args()

    src = osp.abspath(osp.expanduser(args.input_root))
    out = osp.abspath(osp.expanduser(args.output_root))
    dst52 = osp.join(out, "motion-xpp")
    dst22 = osp.join(out, "motion-xpp-body22")
    expect_dirs(src, [args.motion_subdir, args.text_subdir])
    check_output(src, dst52)
    import spacy

    nlp = spacy.load("en_core_web_sm")

    stats52, stats22 = Welford(POSE_DIM["motion_xpp"]), Welford(POSE_DIM["motion_xpp_body22"])
    index = {}
    for split in SPLITS:
        ids = read_ids(osp.join(args.split_dir, f"motion_xpp_{split}.txt"))
        kept, dropped = [], {"missing_motion": 0, "missing_text": 0, "bad_width": 0,
                             "too_short": 0}
        for name in ids:
            mp = osp.join(src, args.motion_subdir, name + ".npy")
            tp = osp.join(src, args.text_subdir, name + ".txt")
            if not osp.exists(mp):
                dropped["missing_motion"] += 1
                continue
            if not osp.exists(tp):
                dropped["missing_text"] += 1
                continue
            with open(tp, encoding="utf-8") as f:
                captions = [(line.strip(), tag_caption(line, nlp)) for line in f]
            captions = [(caption, tagged) for caption, tagged in captions if tagged]
            if not captions:
                dropped["missing_text"] += 1
                continue
            m = np.load(mp)
            if m.ndim != 2 or m.shape[-1] != POSE_DIM["motion_xpp"]:
                dropped["bad_width"] += 1
                continue
            if m.shape[0] < args.min_length:
                dropped["too_short"] += 1
                continue

            b22 = slice_body22(m)
            place(mp, osp.join(dst52, "new_joint_vecs", name + ".npy"), args.link)
            d22 = osp.join(dst22, "new_joint_vecs", name + ".npy")
            os.makedirs(osp.dirname(d22), exist_ok=True)
            np.save(d22, b22)
            _write_text(osp.join(dst52, "texts", name + ".txt"), "".join(f"{c}\n" for c, _ in captions))
            _write_text(osp.join(dst22, "texts", name + ".txt"), "".join(t for _, t in captions))
            if split == "train":
                stats52.add(m)
                stats22.add(b22)
            kept.append((name, int(m.shape[0])))

        for d in (dst52, dst22):
            _write_text(osp.join(d, "split", f"{split}.txt"), "".join(f"{n}\n" for n, _ in kept))
        index[split] = kept
        if any(dropped.values()):
            print(f"[prepare_motion_xpp] {split}: dropped "
                  f"{dict((k, v) for k, v in dropped.items() if v)}")
        if len(kept) != len(ids):
            print(f"[prepare_motion_xpp] WARNING {split}: {len(kept)} clips, the fixed split has "
                  f"{len(ids)}")

    released = [osp.join(src, n) for n in ("Mean.npy", "Std.npy")]
    if all(osp.isfile(p) for p in released):
        m52, s52 = (np.load(p) for p in released)
        print(f"[prepare_motion_xpp] 52-joint statistics from {src}")
    else:
        m52, s52 = stats52.finish()
        print("[prepare_motion_xpp] 52-joint statistics computed on the train split")
    for d, (mean, std) in ((dst52, (m52, s52)), (dst22, stats22.finish())):
        np.save(osp.join(d, "Mean.npy"), mean)
        np.save(osp.join(d, "Std.npy"), std)
        with open(osp.join(d, "lengths.json"), "w", encoding="utf-8") as f:
            json.dump({s: dict(v) for s, v in index.items()}, f, indent=1, sort_keys=True)
    summarize("motion_xpp", f"{dst52} and {dst22}", index)


if __name__ == "__main__":
    main()
