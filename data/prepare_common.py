"""Staging helpers shared by the ``prepare_*.py`` scripts."""
from __future__ import annotations

import json
import os
import os.path as osp
import shutil

import numpy as np

POSE_DIM = {"humanml3d": 263, "kit_ml": 251, "motion_xpp": 623, "motion_xpp_body22": 263}


def expect_dirs(root, names):
    missing = [n for n in names if not osp.isdir(osp.join(root, n))]
    if missing:
        raise SystemExit(f"[prepare] missing directories under {root}: {missing}\n"
                         f"See data/README.md for the expected layout.")


def expect_files(root, names):
    missing = [n for n in names if not osp.isfile(osp.join(root, n))]
    if missing:
        raise SystemExit(f"[prepare] missing files under {root}: {missing}\n"
                         f"See data/README.md for the expected layout.")


def read_ids(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def check_output(src, dst):
    if osp.isdir(dst) and osp.samefile(src, dst):
        raise SystemExit(f"[prepare] {dst} is the input folder as well, choose another --output-root")


def place(src_file, dst_file, link):
    """Copy or link one file. Files that exist already are kept."""
    os.makedirs(osp.dirname(dst_file), exist_ok=True)
    if osp.lexists(dst_file):
        return
    if link:
        os.symlink(osp.abspath(src_file), dst_file)
    else:
        shutil.copyfile(src_file, dst_file + ".tmp")
        os.replace(dst_file + ".tmp", dst_file)      # an interrupted copy never gets the final name


def stage_split(src, dst, split, pose_dim, min_length, expected_n, link=False):
    """Copy/link one split's motions and texts; return the kept ``(id, length)`` pairs.

    A sample is kept if its motion and text exist and the motion has the expected feature width and at
    least ``min_length`` frames. ``expected_n`` is the size of the official split before this filter.
    """
    ids = read_ids(osp.join(src, f"{split}.txt"))
    if len(ids) != expected_n:
        print(f"[prepare] WARNING {split}.txt lists {len(ids)} samples, the official split has "
              f"{expected_n}")
    kept, dropped = [], {"missing_motion": 0, "missing_text": 0, "bad_width": 0, "too_short": 0}
    for name in ids:
        mp = osp.join(src, "new_joint_vecs", name + ".npy")
        tp = osp.join(src, "texts", name + ".txt")
        if not osp.exists(mp):
            dropped["missing_motion"] += 1
            continue
        if not osp.exists(tp):
            dropped["missing_text"] += 1
            continue
        m = np.load(mp, mmap_mode="r")
        if m.ndim != 2 or m.shape[-1] != pose_dim:
            dropped["bad_width"] += 1
            continue
        if m.shape[0] < min_length:
            dropped["too_short"] += 1
            continue
        place(mp, osp.join(dst, "new_joint_vecs", name + ".npy"), link)
        place(tp, osp.join(dst, "texts", name + ".txt"), link)
        kept.append((name, int(m.shape[0])))
    with open(osp.join(dst, f"{split}.txt"), "w", encoding="utf-8") as f:
        f.write("".join(f"{n}\n" for n, _ in kept))
    if any(dropped.values()):
        print(f"[prepare] {split}: dropped {dict((k, v) for k, v in dropped.items() if v)}")
    return kept


def write_index(dst, index, stats_from=None, stats_names=("Mean.npy", "Std.npy")):
    """Write ``lengths.json`` (sample id -> frame count per split) and copy the statistics."""
    with open(osp.join(dst, "lengths.json"), "w", encoding="utf-8") as f:
        json.dump({s: dict(pairs) for s, pairs in index.items()}, f, indent=1, sort_keys=True)
    if stats_from:
        for name in stats_names:
            shutil.copyfile(osp.join(stats_from, name), osp.join(dst, name))


def summarize(dataset, dst, index):
    counts = " / ".join(f"{s}={len(v)}" for s, v in index.items())
    print(f"[prepare_{dataset}] staged to {dst}\n[prepare_{dataset}] {counts}")
