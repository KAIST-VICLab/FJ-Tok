"""Tokenizers of the controlled study.

    t2m_gpt.py       T2M-GPT       discrete     T/4 x 1 x 512
    momask.py        MoMask        discrete     T/4 x 1 x 512
    parco.py         ParCo         discrete     T/4 x 6 x 128
    mogents.py       MoGenTS       discrete     T/4 x 7 x 1024
    mld.py           MLD           continuous   1   x 1 x 256
    salad.py         SALAD         continuous   T/4 x 7 x 32
    motionhiflow.py  MotionHiFlow  continuous   T/4 x 6 x 16
    fj_tok/          FJ-Tok        continuous   T/4 x 7 x 32

All but FJ-Tok are adapters that import the official code from ``${reference_root}``.
"""
from .common import MotionTokenizer, NormalizationBridge, build_tokenizer

__all__ = ["MotionTokenizer", "NormalizationBridge", "build_tokenizer"]
