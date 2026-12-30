# Third-party code and assets

The baselines are not part of this repository. `models/tokenizers/` imports their architectures from the
official repositories. Clone them into `reference/`, or into the folder given by `--reference-root` or
`$FJTOK_REFERENCE_ROOT`, under these names:

```bash
git clone https://github.com/seokhyeonhong/salad                reference/SALAD
git clone https://github.com/EricGuo5513/momask-codes           reference/MoMask
git clone https://github.com/ai-lh/MotionHiFlow                 reference/MotionHiFlow
git clone https://github.com/Mael-zys/T2M-GPT                   reference/T2M-GPT
git clone https://github.com/qrzou/ParCo                        reference/ParCo
git clone https://github.com/weihaosky/mogents                  reference/mogents
git clone https://github.com/ChenFengYe/motion-latent-diffusion reference/motion-latent-diffusion
```

FJ-Tok needs SALAD and MoMask. The others are only needed for their own tokenizers, and MotionHiFlow also
for the tokenizer swap. Download the released tokenizer weights as described in each repository.
`configs/tokenizers/*.yaml` contains the paths where they are expected.

| Folder | License | Used here |
| :--- | :--- | :--- |
| `SALAD` | none stated | VAE of SALAD and FJ-Tok, tokenizer swap |
| `MoMask` | MIT | MoMask tokenizer; evaluator networks, dataset and metrics |
| `MotionHiFlow` | MIT (README) | MotionHiFlow VAE, tokenizer swap |
| `T2M-GPT` | Apache-2.0 | T2M-GPT tokenizer |
| `ParCo` | Apache-2.0 | ParCo tokenizer |
| `mogents` | MIT (README) | MoGenTS tokenizer |
| `motion-latent-diffusion` | MIT | MLD VAE |

We used T2M-GPT at commit `b1446f1`, MoGenTS at `4128804` and MLD at `081ce31`.

SALAD states no license, so its code is imported and never copied. For the 52 joints of Motion-X++, the
hands are added to the imported skeleton at run time, and the posterior gets the right size
(`models/tokenizers/salad.py`).

Some passages follow code under the MIT License: `models/tokenizers/mogents.py` follows the encoding and
decoding of MoGenTS, the window indexing in `studies/controlled.py` follows `MotionDataset` of MoMask
(Copyright (c) 2023 Chuan Guo), and `WordTextEncoder` in `evaluate.py` follows `TextEncoderBiGRUCo` of
[Guo et al.](https://github.com/EricGuo5513/text-to-motion). CJTConv adapts the joint-time convolution of
[MS-G3D](https://github.com/kenziyuliu/MS-G3D).

The weights of the text-motion evaluators and the GloVe vectors come from the MoMask repository, those of
the 52-joint evaluator from [OpenTMA](https://github.com/LinghaoChan/OpenTMA). See
[data/README.md](data/README.md). Datasets and weights remain under their own licenses.
