"""Run a script of the SALAD repository with FJ-Tok in place of its VAE. Started by swap_salad.py with
that repository as working directory:

    python <this file> train_denoiser.py <arguments of train_denoiser.py>
"""
from __future__ import annotations

import os
import os.path as osp
import runpy
import sys

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

from models.tokenizers.common import official_namespace
from models.tokenizers.fj_tok import insert_cjtconv, insert_fge


def main():
    repo = os.getcwd()
    with official_namespace(osp.dirname(repo), osp.basename(repo)):
        from models.skeleton.conv import ResSTConv                             # official
        from models.vae.model import VAE                                       # official

        official_init = VAE.__init__

        def init(self, opt):
            official_init(self, opt)
            insert_fge(self, opt)
            insert_cjtconv(self, opt, ResSTConv)

        VAE.__init__ = init
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
