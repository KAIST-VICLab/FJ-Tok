#!/usr/bin/env python3
"""Stage a HumanML3D build of the official repository (https://github.com/EricGuo5513/HumanML3D).

    python data/prepare_humanml3d.py --input-root <HumanML3D> --output-root <data root>

``<HumanML3D>`` contains ``new_joint_vecs/<id>.npy`` with 263 features, ``texts/<id>.txt``,
``Mean.npy``, ``Std.npy``, ``train.txt``, ``val.txt`` and ``test.txt``. The official statistics are
copied, not recomputed.
"""
from __future__ import annotations

import argparse
import os
import os.path as osp
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from data.prepare_common import (POSE_DIM, check_output, expect_dirs, expect_files, stage_split,
                                 summarize, write_index)

EXPECTED = {"train": 23384, "val": 1460, "test": 4384}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-root", required=True)
    ap.add_argument("--output-root", required=True, help="writes <output-root>/humanml3d/")
    ap.add_argument("--min-length", type=int, default=40)
    ap.add_argument("--link", action="store_true", help="symlink the files instead of copying them")
    args = ap.parse_args()

    src = osp.abspath(osp.expanduser(args.input_root))
    dst = osp.join(osp.abspath(osp.expanduser(args.output_root)), "humanml3d")
    expect_dirs(src, ["new_joint_vecs", "texts"])
    expect_files(src, ["Mean.npy", "Std.npy", "train.txt", "val.txt", "test.txt"])
    check_output(src, dst)
    os.makedirs(dst, exist_ok=True)

    index = {}
    for split, expected_n in EXPECTED.items():
        index[split] = stage_split(src, dst, split, pose_dim=POSE_DIM["humanml3d"],
                                   min_length=args.min_length, expected_n=expected_n,
                                   link=args.link)
    write_index(dst, index, stats_from=src)
    summarize("humanml3d", dst, index)


if __name__ == "__main__":
    main()
