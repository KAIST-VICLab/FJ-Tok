<div align="center">
<h2>[AAAI 2027] What Makes a Good Motion Tokenizer for 3D Human Motion Generation?</h2>

<div>
    <a href='https://therealchenyun.github.io/' target='_blank'>Yun Chen</a>&nbsp;&nbsp;&nbsp;&nbsp;
    <a href='https://jeonghyeokdo.github.io/' target='_blank'>Jeonghyeok Do</a><sup>†</sup>&nbsp;&nbsp;&nbsp;&nbsp;
    <a href='https://www.viclab.kaist.ac.kr/' target='_blank'>Munchurl Kim</a><sup>†</sup>
</div>
<br>
<div>
    <sup>†</sup>Co-corresponding authors
</div>
<div>
    Korea Advanced Institute of Science and Technology (KAIST), South Korea
</div>

<div>
    <h4 align="center">
        <img alt="Project Page (coming soon)" src="https://img.shields.io/badge/🏠-Project%20Page%20Coming%20Soon-blue">
        <img alt="AAAI 2027" src="https://img.shields.io/badge/2027-AAAI-brightgreen">
        <!-- ARXIV_BADGE_START -->
        <img alt="arXiv (coming soon)" src="https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b.svg">
        <!-- ARXIV_BADGE_END -->
        <img alt="GitHub Repo stars" src="https://img.shields.io/github/stars/KAIST-VICLab/FJ-Tok">
    </h4>
</div>
</div>

---

This repository is the official implementation of **"What Makes a Good Motion Tokenizer for 3D Human Motion Generation?"**.

Most motion generation systems introduce a new tokenizer together with a new generator, which leaves their individual contributions difficult to disentangle. This work studies the tokenizer in isolation and introduces **FJ-Tok**, the Feature-Grouped Joint-Time Tokenizer.

* 🔬 **Controlled Study of Motion Tokenizers:** Only the tokenizer varies, while the generator (DiT or MMDiT), its training, the sampling and the evaluation stay the same.
* 🧩 **FJ-Tok:** Feature-Group Embedding (FGE) shares one projection per feature type across all joints. Coupled Joint-Time Convolution (CJTConv) aggregates neighboring joints and adjacent frames in a single operation.
* 📈 **Better Generation:** FJ-Tok achieves the lowest generation FID (gFID) in seven of eight dataset–generator settings. As a replacement for the native tokenizers on HumanML3D, it lowers the FID of SALAD from 0.076 to 0.045 and that of MotionHiFlow from 0.032 to 0.030, with their official generators and recipes.

---

## 📧 News
- **Dec 2026:** Code is released.
- **Dec 2026:** FJ-Tok accepted to AAAI 2027. :tada:

## 🖼️ Method Overview
<div align="center">
    <img src="assets/overview.png" alt="Overview of FJ-Tok" width="100%">
</div>
<p align="center"><sub><b>Figure 2. Overview of FJ-Tok.</b> (a) Conventional joint-wise embedding applies separate projections to individual joints. (b) Existing methods process skeletal and temporal dependencies with separate operators. (c) FGE applies feature-group projections shared across joints before joint-wise refinement, with foot-contact states incorporated into the velocity group. (d) CJTConv applies a coupled joint–time convolution to a reference joint and its one-hop skeletal neighbors across adjacent frames.</sub></p>

## 📊 Results
The figures and tables are from the paper. gFID and rFID are the FID of the generated and of the reconstructed motions. MPJPE is in mm.

### Controlled Comparison
<div align="center">
    <img src="assets/controlled_study.png" alt="Relative gFID of five motion tokenizers in eight dataset-generator settings" width="62%">
</div>
<p align="center"><sub><b>Figure 1. Controlled study of motion tokenizers across datasets.</b> We vary only the tokenizer while keeping each generator architecture and training protocol unchanged. FJ-Tok achieves the lowest gFID in most DiT and MMDiT settings. Percentages denote relative improvements over the strongest competing tokenizer.</sub></p>

<p align="center"><sub><b>Table 1. Controlled comparison on HumanML3D.</b> Only the tokenizer varies. Except for the MMDiT gFID column, all generation results use the naive DiT. We report mean±std over three sampling seeds. <b>Bold</b> and <ins>underlined</ins> values denote the best and second-best results, respectively.</sub></p>

| Method | Venue | Latent shape | rFID ↓ | MPJPE ↓ | gFID ↓<br>DiT | gFID ↓<br>MMDiT | R-Prec. ↑<br>Top-1 | R-Prec. ↑<br>Top-2 | R-Prec. ↑<br>Top-3 | MM-Dist ↓ | Div. → | MModality ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Real motion* | – | – | – | – | 0.002<sub>±.000</sub> | 0.002<sub>±.000</sub> | 0.511<sub>±.003</sub> | 0.703<sub>±.003</sub> | 0.797<sub>±.002</sub> | 2.974<sub>±.008</sub> | 9.503<sub>±.065</sub> | – |
| *Discrete latent* |  |  |  |  |  |  |  |  |  |  |  |  |
| T2M-GPT | CVPR'23 | T/4×1×512 | 0.059 | 58.26 | 2.430<sub>±.054</sub> | 0.319<sub>±.017</sub> | 0.375<sub>±.008</sub> | 0.558<sub>±.006</sub> | 0.668<sub>±.005</sub> | 4.028<sub>±.014</sub> | 9.140<sub>±.120</sub> | **3.498** |
| MoMask | CVPR'24 | T/4×1×512 | 0.018 | 29.54 | 0.375<sub>±.004</sub> | 0.258<sub>±.012</sub> | 0.457<sub>±.011</sub> | 0.650<sub>±.006</sub> | 0.758<sub>±.004</sub> | 3.258<sub>±.029</sub> | 9.140<sub>±.126</sub> | 2.786 |
| ParCo | ECCV'24 | T/4×6×128 | 0.030 | 57.25 | 0.366<sub>±.020</sub> | 0.197<sub>±.015</sub> | 0.469<sub>±.007</sub> | 0.663<sub>±.004</sub> | 0.764<sub>±.003</sub> | 3.273<sub>±.023</sub> | <ins>9.393</ins><sub>±.093</sub> | 2.993 |
| MoGenTS | NeurIPS'24 | T/4×7×1024 | **0.005** | <ins>16.24</ins> | 1.933<sub>±.042</sub> | 1.049<sub>±.039</sub> | 0.378<sub>±.008</sub> | 0.574<sub>±.008</sub> | 0.696<sub>±.006</sub> | 3.756<sub>±.021</sub> | 8.578<sub>±.181</sub> | <ins>3.426</ins> |
| *Continuous latent* |  |  |  |  |  |  |  |  |  |  |  |  |
| MLD | CVPR'23 | 1×1×256 | 0.349 | 63.48 | 0.472<sub>±.020</sub> | 0.442<sub>±.019</sub> | 0.479<sub>±.003</sub> | 0.668<sub>±.008</sub> | 0.773<sub>±.005</sub> | 3.175<sub>±.025</sub> | 9.263<sub>±.265</sub> | 2.284 |
| SALAD | CVPR'25 | T/4×7×32 | <ins>0.006</ins> | **10.99** | 0.135<sub>±.017</sub> | <ins>0.077</ins><sub>±.007</sub> | <ins>0.529</ins><sub>±.004</sub> | <ins>0.723</ins><sub>±.004</sub> | <ins>0.816</ins><sub>±.001</sub> | <ins>2.917</ins><sub>±.008</sub> | 9.277<sub>±.108</sub> | 2.785 |
| MotionHiFlow | CVPR'26 | T/4×6×16 | 0.010 | 17.13 | <ins>0.087</ins><sub>±.008</sub> | 0.112<sub>±.008</sub> | **0.538**<sub>±.008</sub> | **0.724**<sub>±.006</sub> | **0.822**<sub>±.002</sub> | **2.889**<sub>±.025</sub> | 9.352<sub>±.117</sub> | 2.207 |
| **FJ-Tok (Ours)** | – | T/4×7×32 | 0.027 | 30.91 | **0.068**<sub>±.008</sub> | **0.054**<sub>±.010</sub> | **0.538**<sub>±.012</sub> | **0.724**<sub>±.004</sub> | 0.814<sub>±.001</sub> | <ins>2.917</ins><sub>±.010</sub> | **9.541**<sub>±.019</sub> | 2.442 |

<p align="center"><sub><b>Table 2. Controlled comparison on KIT-ML.</b> Only the tokenizer varies. Except for the MMDiT gFID column, all generation results use the naive DiT. <b>Bold</b> and <ins>underlined</ins> values denote the best and second-best results, respectively.</sub></p>

| Method | rFID ↓ | MPJPE ↓ | gFID ↓<br>DiT | gFID ↓<br>MMDiT | R-Prec. ↑<br>Top-1 | R-Prec. ↑<br>Top-2 | R-Prec. ↑<br>Top-3 | MM-Dist ↓ | Div. → | MModality ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Real motion* | – | – | 0.031<sub>±.004</sub> | 0.031<sub>±.004</sub> | 0.424<sub>±.005</sub> | 0.649<sub>±.006</sub> | 0.779<sub>±.006</sub> | 2.788<sub>±.012</sub> | 11.080<sub>±.097</sub> | – |
| *Discrete latent* |  |  |  |  |  |  |  |  |  |  |
| T2M-GPT | 0.709 | 46.04 | 0.377<sub>±.062</sub> | <ins>0.327</ins><sub>±.038</sub> | 0.388<sub>±.012</sub> | 0.606<sub>±.010</sub> | 0.717<sub>±.007</sub> | 3.232<sub>±.033</sub> | **11.048**<sub>±.143</sub> | **2.249** |
| MoMask | 0.114 | 37.59 | 0.495<sub>±.050</sub> | 0.453<sub>±.031</sub> | 0.386<sub>±.013</sub> | 0.599<sub>±.010</sub> | 0.719<sub>±.016</sub> | 3.248<sub>±.059</sub> | 10.758<sub>±.235</sub> | <ins>1.987</ins> |
| ParCo | 0.351 | 45.21 | 0.412<sub>±.039</sub> | <ins>0.327</ins><sub>±.018</sub> | 0.403<sub>±.014</sub> | 0.632<sub>±.009</sub> | 0.760<sub>±.005</sub> | 3.045<sub>±.027</sub> | 10.844<sub>±.193</sub> | 1.657 |
| MoGenTS | **0.035** | 20.73 | 1.556<sub>±.070</sub> | 0.546<sub>±.071</sub> | 0.389<sub>±.006</sub> | 0.602<sub>±.017</sub> | 0.721<sub>±.013</sub> | 3.342<sub>±.040</sub> | 10.808<sub>±.281</sub> | 1.927 |
| *Continuous latent* |  |  |  |  |  |  |  |  |  |  |
| SALAD | 0.078 | **11.60** | **0.252**<sub>±.017</sub> | 0.364<sub>±.030</sub> | <ins>0.436</ins><sub>±.007</sub> | <ins>0.647</ins><sub>±.013</sub> | 0.766<sub>±.020</sub> | 2.927<sub>±.038</sub> | <ins>10.904</ins><sub>±.305</sub> | 1.767 |
| MotionHiFlow | <ins>0.055</ins> | <ins>20.04</ins> | 0.305<sub>±.040</sub> | 0.419<sub>±.033</sub> | <ins>0.436</ins><sub>±.007</sub> | **0.660**<sub>±.008</sub> | **0.771**<sub>±.012</sub> | **2.906**<sub>±.036</sub> | 10.648<sub>±.093</sub> | 1.612 |
| **FJ-Tok (Ours)** | 0.081 | 24.57 | <ins>0.272</ins><sub>±.018</sub> | **0.249**<sub>±.036</sub> | **0.442**<sub>±.012</sub> | 0.644<sub>±.024</sub> | <ins>0.770</ins><sub>±.020</sub> | <ins>2.907</ins><sub>±.052</sub> | 10.868<sub>±.303</sub> | 1.600 |

<p align="center"><sub><b>Table 3. Controlled comparison on Motion-X++.</b> We evaluate 52-joint whole-body and 22-joint body-only motion. Except for the MMDiT gFID column, all generation results use the naive DiT.</sub></p>

| Method | rFID ↓ | MPJPE ↓ | gFID ↓<br>DiT | gFID ↓<br>MMDiT | R-Prec. ↑<br>Top-1 | R-Prec. ↑<br>Top-2 | R-Prec. ↑<br>Top-3 | MM-Dist ↓ | Div. → | MModality ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *52 joints, whole body* |  |  |  |  |  |  |  |  |  |  |
| T2M-GPT | 2.130 | 143.45 | 2.843<sub>±.022</sub> | 3.382<sub>±.045</sub> | 0.198<sub>±.007</sub> | 0.345<sub>±.004</sub> | 0.457<sub>±.005</sub> | 4.510<sub>±.033</sub> | 7.659<sub>±.137</sub> | **4.352** |
| MoMask | 0.742 | 68.46 | 0.811<sub>±.023</sub> | 0.788<sub>±.014</sub> | 0.266<sub>±.004</sub> | 0.443<sub>±.005</sub> | 0.570<sub>±.010</sub> | 3.483<sub>±.027</sub> | 8.637<sub>±.296</sub> | 2.512 |
| SALAD | **0.114** | <ins>56.33</ins> | 0.269<sub>±.010</sub> | <ins>0.180</ins><sub>±.009</sub> | <ins>0.376</ins><sub>±.006</sub> | **0.588**<sub>±.004</sub> | <ins>0.719</ins><sub>±.006</sub> | **2.583**<sub>±.009</sub> | 9.218<sub>±.058</sub> | 1.777 |
| MotionHiFlow | <ins>0.377</ins> | **48.77** | <ins>0.238</ins><sub>±.002</sub> | 0.321<sub>±.010</sub> | 0.367<sub>±.006</sub> | 0.579<sub>±.004</sub> | 0.713<sub>±.005</sub> | <ins>2.584</ins><sub>±.002</sub> | 8.949<sub>±.123</sub> | <ins>2.926</ins> |
| **FJ-Tok (Ours)** | 0.472 | 65.14 | **0.167**<sub>±.000</sub> | **0.174**<sub>±.005</sub> | **0.381**<sub>±.006</sub> | <ins>0.585</ins><sub>±.006</sub> | **0.721**<sub>±.006</sub> | 2.695<sub>±.004</sub> | 9.098<sub>±.269</sub> | 1.865 |
| *22 joints, body only* |  |  |  |  |  |  |  |  |  |  |
| T2M-GPT | 1.274 | 77.79 | 1.661<sub>±.085</sub> | 2.061<sub>±.073</sub> | 0.070<sub>±.003</sub> | 0.129<sub>±.005</sub> | 0.182<sub>±.004</sub> | 6.309<sub>±.025</sub> | 5.594<sub>±.146</sub> | <ins>3.068</ins> |
| MoMask | 0.195 | 41.38 | 1.357<sub>±.021</sub> | 1.676<sub>±.030</sub> | 0.081<sub>±.003</sub> | 0.152<sub>±.003</sub> | 0.213<sub>±.002</sub> | 5.977<sub>±.010</sub> | 5.708<sub>±.151</sub> | 2.795 |
| ParCo | 0.236 | 74.55 | 0.757<sub>±.046</sub> | 0.986<sub>±.039</sub> | 0.079<sub>±.003</sub> | 0.147<sub>±.005</sub> | 0.206<sub>±.004</sub> | 5.710<sub>±.015</sub> | 5.760<sub>±.156</sub> | **3.410** |
| MoGenTS | <ins>0.093</ins> | 30.99 | 1.041<sub>±.033</sub> | 1.099<sub>±.024</sub> | 0.083<sub>±.003</sub> | 0.154<sub>±.003</sub> | **0.222**<sub>±.006</sub> | 5.643<sub>±.014</sub> | 5.702<sub>±.156</sub> | 3.066 |
| SALAD | 0.097 | <ins>29.83</ins> | 0.166<sub>±.014</sub> | 0.110<sub>±.004</sub> | <ins>0.091</ins><sub>±.004</sub> | **0.162**<sub>±.005</sub> | 0.216<sub>±.002</sub> | 5.700<sub>±.021</sub> | 5.838<sub>±.109</sub> | 1.840 |
| MotionHiFlow | **0.073** | **23.38** | <ins>0.079</ins><sub>±.004</sub> | <ins>0.109</ins><sub>±.006</sub> | 0.087<sub>±.005</sub> | <ins>0.155</ins><sub>±.005</sub> | <ins>0.220</ins><sub>±.005</sub> | <ins>5.558</ins><sub>±.013</sub> | 5.672<sub>±.125</sub> | 2.113 |
| **FJ-Tok (Ours)** | 0.184 | 35.36 | **0.078**<sub>±.001</sub> | **0.104**<sub>±.003</sub> | **0.095**<sub>±.002</sub> | **0.162**<sub>±.004</sub> | 0.218<sub>±.007</sub> | **5.535**<sub>±.006</sub> | 5.862<sub>±.170</sub> | 2.836 |

### Qualitative Comparison
<div align="center">
    <img src="assets/qualitative.jpg" alt="Motions generated by the same DiT with five tokenizers for three captions" width="100%">
</div>
<p align="center"><sub><b>Figure 3. Qualitative comparison under a shared generator.</b> With the DiT and training protocol fixed, FJ-Tok better preserves the characteristic delivery stride in curling, repeated cymbal-playing motion, and banjo-playing arm configuration.</sub></p>

### FJ-Tok in SALAD and MotionHiFlow
<p align="center"><sub><b>Table 4. Tokenizer swap on HumanML3D.</b> We retain each framework's official generator and recipe and replace only its tokenizer with FJ-Tok.</sub></p>

| Generator | Tokenizer | FID ↓ | R-Prec. ↑ | MM-Dist ↓ | Div. → |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Real motion (measured under their eval)* | – | – | 0.511<sub>±.003</sub> | 2.974<sub>±.008</sub> | 9.503<sub>±.065</sub> |
| SALAD | theirs (published) | 0.076<sub>±.002</sub> | **0.581**<sub>±.003</sub> | 2.649<sub>±.009</sub> | 9.696<sub>±.096</sub> |
| SALAD | **FJ-Tok (swap)** | **0.045**<sub>±.005</sub> | 0.570<sub>±.002</sub> | **2.646**<sub>±.006</sub> | **9.564**<sub>±.093</sub> |
| MotionHiFlow | theirs (published) | 0.032<sub>±.002</sub> | 0.563<sub>±.003</sub> | 2.691<sub>±.009</sub> | **9.504**<sub>±.071</sub> |
| MotionHiFlow | **FJ-Tok (swap)** | **0.030**<sub>±.001</sub> | **0.568**<sub>±.003</sub> | **2.648**<sub>±.010</sub> | 9.491<sub>±.103</sub> |

### Component Ablation
<p align="center"><sub><b>Table 5. FJ-Tok component ablation on HumanML3D.</b> All variants use the controlled DiT protocol with SALAD's official evaluator normalization. Complexity is measured for the tokenizer.</sub></p>

| Method | rFID ↓ | gFID ↓ | R-Prec. ↑ | Param. (M) ↓ | FLOPs (G) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SALAD (Baseline) | 0.006 | 0.135 | 0.529 | <ins>0.168</ins> | **0.568** |
| + FGE | 0.042 | <ins>0.089</ins> | <ins>0.535</ins> | **0.158** | <ins>0.621</ins> |
| + CJTConv | **0.005** | 0.152 | 0.522 | 0.180 | 0.657 |
| **+ FGE + CJTConv (FJ-Tok)** | 0.027 | **0.068** | **0.538** | 0.170 | 0.711 |

## 🚀 Code Release
- ✅ Data preparation for HumanML3D, KIT-ML and Motion-X++
- ✅ Training of FJ-Tok and of its ablations
- ✅ Controlled study: latent caching, DiT and MMDiT training, evaluation
- ✅ Tokenizer swaps in SALAD and MotionHiFlow

## ⚙️ Installation
```bash
git clone https://github.com/KAIST-VICLab/FJ-Tok.git
cd FJ-Tok
pip install -r requirements.txt      # Python 3.10 or later
```
The other tokenizers, including the SALAD VAE on which FJ-Tok is built, and the evaluators are imported from their official repositories. [THIRD_PARTY.md](THIRD_PARTY.md) lists them with the commands to clone them into `reference/`. Afterwards, check the installation:
```bash
python tools/validate_package.py
```

## 🗂️ Data Preparation
[data/README.md](data/README.md) describes the preparation of HumanML3D, KIT-ML and Motion-X++ and of the evaluators.

Datasets, outputs and official repositories are expected in `datasets/`, `outputs/` and `reference/`. Other folders can be given with `--data-root`, `--output-root` and `--reference-root`, or with `$FJTOK_DATA_ROOT`, `$FJTOK_OUTPUT_ROOT` and `$FJTOK_REFERENCE_ROOT`.

## 🏋️ Training FJ-Tok
This repository contains no trained weights. FJ-Tok is trained with the recipe of SALAD:
```bash
python train_tokenizer.py --dataset humanml3d --tokenizer fj_tok
```
As in SALAD, the motions are normalized with the statistics of the text-motion evaluator, but on 52 joints with those of the dataset. The weights with the lowest reconstruction FID on the validation split are saved as `outputs/tokenizers/humanml3d_fj_tok/net_best_fid.pt`.

The datasets are `--dataset humanml3d`, `kit_ml`, `motion_xpp` (52 joints) and `motion_xpp --dataset-variant body22` (22 joints).

## 🔬 Controlled Study
The tokenizer is frozen, its latents of the training clips are computed once, and a generator is trained on them from scratch:
```bash
CKPT=outputs/tokenizers/humanml3d_fj_tok/net_best_fid.pt

python tools/cache_latents.py --dataset humanml3d --tokenizer fj_tok --tokenizer-ckpt $CKPT
python train_generator.py --dataset humanml3d --tokenizer fj_tok --generator dit
python evaluate.py --dataset humanml3d --tokenizer fj_tok --tokenizer-ckpt $CKPT --generator dit --sweep --multimodality
```
`--generator` is `dit` or `mmdit`. `--sweep` selects the checkpoint with the lowest gFID on the validation split and evaluates it on the test split. `studies/controlled.py` runs the three steps with one command. `--reconstruction` computes rFID and MPJPE of a tokenizer:
```bash
python studies/controlled.py --dataset humanml3d --tokenizer fj_tok --tokenizer-ckpt $CKPT --generator dit --multimodality
python evaluate.py --dataset humanml3d --tokenizer fj_tok --tokenizer-ckpt $CKPT --reconstruction
```

`--tokenizer` is one of the following. Download the released checkpoints from the official repositories first, see [THIRD_PARTY.md](THIRD_PARTY.md). They are found through the paths in `configs/tokenizers/` and need no `--tokenizer-ckpt`.

| `--tokenizer` | HumanML3D, KIT-ML | Motion-X++ |
| :--- | :--- | :--- |
| `t2m_gpt`, `momask`, `salad`, `motionhiflow` | released checkpoint | trained with the official code, which needs changes for 52 joints (see below) |
| `parco`, `mogents` | released checkpoint | trained with the official code, 22 joints only |
| `mld` | released checkpoint, HumanML3D only | – |
| `fj_tok` | `train_tokenizer.py` | `train_tokenizer.py` |

Everything else is the same for all of them:

| Setting | Value |
| :--- | :--- |
| DiT | width 384, 8 blocks, 6 heads |
| MMDiT | width 384, 4 double-stream and 4 single-stream blocks, 6 heads |
| Text encoder | frozen CLIP ViT-B/32, 77 tokens, 10% text dropout |
| Training | rectified flow, AdamW with learning rate 1 × 10<sup>-4</sup>, batch size 64, 100k steps |
| Sampling | 12 Euler steps, classifier-free guidance scale 4.5 |
| Checkpoint | lowest gFID among 40 saved checkpoints |
| Metrics | mean and standard deviation over three sampling seeds; R-Precision, MM-Dist and Diversity also for the real motions; MModality from 100 captions with 30 motions each |

The training latents are kept in GPU memory. On HumanML3D this takes 0.5 GB for FJ-Tok and up to 16 GB for MoGenTS.

<details>
<summary>Training the other tokenizers on Motion-X++</summary>

- Use a copy of `datasets/motion-xpp-body22` (22 joints) or `datasets/motion-xpp` (52 joints) as the HumanML3D folder of the official repository, with the files of `split/` moved one level up.
- On 22 joints, train with the official code and the statistics of the HumanML3D evaluator, which its validation uses as well. SALAD, MotionHiFlow, T2M-GPT and ParCo load them by default. For MoMask and MoGenTS, put `mean.npy` and `std.npy` of the evaluator into the data folder of the official repository as `Mean.npy` and `Std.npy`, and pass `--feat_bias 1`.
- On 52 joints, train with the `Mean.npy` and `Std.npy` of the prepared data, with `--feat_bias 1` for MoMask. The validation of the official code does not cover 52 joints, so compare the checkpoints with `evaluate.py --reconstruction --split val`.
- The official code only supports 21 and 22 joints. For T2M-GPT and MoMask, change the pose dimension to 623 and the number of joints to 52 in `train_vq.py` and in `models/vqvae.py` of T2M-GPT, and the folder of the statistics in `dataset/dataset_VQ.py` of T2M-GPT. Remove the validation together with its data loader and save the weights in its place, because T2M-GPT saves them only there. The SALAD architecture can be trained here on 52 joints with `train_tokenizer.py --tokenizer fj_tok --ablation salad_baseline`. The checkpoint can then be used with `--tokenizer salad`. MotionHiFlow needs skeleton graphs for 52 joints that its repository does not contain.
- `normalization_bridge` in `configs/tokenizers/` is set accordingly. Change it for a tokenizer trained with other statistics, otherwise the results are silently wrong.
- MotionHiFlow also needs the `config.yaml` of its run: add `--set tokenizer.source_config=<run>/config.yaml` wherever `--tokenizer-ckpt` is given.
- For the discrete tokenizers, run `tools/cache_latents.py`, multiply `latent_scale` in `configs/tokenizers/` by the factor that it prints, and run it again.

</details>

### Ablation Studies
| Paper | Arguments |
| :--- | :--- |
| Table 5, SALAD (Baseline) | `--tokenizer salad` |
| Table 5, + FGE | `--tokenizer fj_tok --ablation fge_only` |
| Table 5, + CJTConv | `--tokenizer fj_tok --ablation cjtconv_only` |
| Two refinement layers | `--tokenizer fj_tok_refine2` |
| Figure 5, SALAD with latent width C = 8, 16, 32, 64, normalized with the statistics of the dataset | `--tokenizer salad_c8`, `salad_c16`, `salad_c32`, `salad_c64` |

All but the first are trained with `train_tokenizer.py`. The same arguments select them in the scripts of the controlled study, for example:
```bash
python train_tokenizer.py --dataset humanml3d --tokenizer fj_tok --ablation fge_only
python studies/controlled.py --dataset humanml3d --tokenizer fj_tok --ablation fge_only --generator dit \
    --tokenizer-ckpt outputs/tokenizers/humanml3d_fj_tok_fge_only/net_best_fid.pt
```
`python tools/inspect_model.py --all` prints the parameters and FLOPs of the variants of Table 5.

## 🔁 Tokenizer Swap
```bash
# SALAD
python studies/swap_salad.py --tokenizer fj_tok --tokenizer-ckpt $CKPT
python studies/swap_salad.py --tokenizer fj_tok --test

# MotionHiFlow, uses the latents written by tools/cache_latents.py
python studies/swap_motionhiflow.py --tokenizer fj_tok --tokenizer-ckpt $CKPT
```
The scripts run the official training and test code in `reference/` with FJ-Tok as the tokenizer, or with the native one (`--tokenizer native`). Set up both repositories for HumanML3D as they describe and run the scripts in their environments. The results come from the evaluation of the respective framework, as in Table 4, and are not comparable with those of `evaluate.py`.

## 📝 Implementation Notes
- **FGE:** RMSNorm follows each feature-group projection. The SwiGLU fusion and the joint-wise projection are residual and start at zero. Pose vectors are normalized, but the contact indicator and the sigmoid readout use the binary contact states.
- **CJTConv:** The adjacency matrix contains self-loops and is row-normalized. Each layer is preceded by GroupNorm and SiLU, without dropout.
- **Latent shape:** T/4 × 7 × 32 (time × latent skeletal nodes × channels), and T/4 × 9 × 32 on 52 joints, with one additional node per hand.
- **Discrete tokenizers:** The latents are the codebook embeddings, scaled by their inverse standard deviation. Generated latents are decoded directly, without projection to the codebook.
- **Clip length:** The generators do not attend to the frames after the end of a clip. In the controlled study, every clip is encoded and decoded at its own length, while the tokenizer swaps keep the padded batches of the official code. The training latents cover at most the first 196 frames of a clip, and so does the evaluation on 52 joints. The other evaluations use the dataset class of Guo et al., which leaves out clips of 200 frames or more.

## 📁 Repository Structure
```
configs/
├── controlled/              DiT and MMDiT, their training and sampling
├── datasets/
├── swap/
└── tokenizers/
data/                        dataset preparation and Motion-X++ splits
models/
├── generators/              DiT, MMDiT, rectified flow, CLIP text encoder
└── tokenizers/
    ├── common.py            interface between tokenizers and generators
    ├── fj_tok/
    │   ├── fge.py           Feature-Group Embedding
    │   ├── cjtconv.py       Coupled Joint-Time Convolution
    │   └── tokenizer.py     FJ-Tok
    └── ...                  adapters for the official tokenizers
studies/                     controlled study and tokenizer swaps
tools/                       latent caching, model inspection, self-check
train_tokenizer.py
train_generator.py
evaluate.py
```

## 🙏 Acknowledgements
FJ-Tok builds on the encoder-decoder layout of [SALAD](https://github.com/seokhyeonhong/salad), and CJTConv adapts the joint-time convolution of [MS-G3D](https://github.com/kenziyuliu/MS-G3D). The study uses the official code of [SALAD](https://github.com/seokhyeonhong/salad), [MotionHiFlow](https://github.com/ai-lh/MotionHiFlow), [MoGenTS](https://github.com/weihaosky/mogents), [ParCo](https://github.com/qrzou/ParCo), [MoMask](https://github.com/EricGuo5513/momask-codes), [T2M-GPT](https://github.com/Mael-zys/T2M-GPT) and [MLD](https://github.com/ChenFengYe/motion-latent-diffusion), and the evaluators of [Guo et al.](https://github.com/EricGuo5513/text-to-motion) and [OpenTMA](https://github.com/LinghaoChan/OpenTMA). We thank the authors for releasing their work.

## 📜 License
The code is released under the [MIT License](LICENSE). The official repositories, their weights and the datasets are not included and remain under their own licenses.

## 📑 Citation
If you find FJ-Tok useful, please consider citing:
```BibTeX
@inproceedings{chen2027fjtok,
  title={What Makes a Good Motion Tokenizer for 3D Human Motion Generation?},
  author={Chen, Yun and Do, Jeonghyeok and Kim, Munchurl},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
