# Data

| Dataset | Source | Preparation |
| :--- | :--- | :--- |
| HumanML3D | [EricGuo5513/HumanML3D](https://github.com/EricGuo5513/HumanML3D) | `python data/prepare_humanml3d.py --input-root <HumanML3D> --output-root datasets` |
| KIT-ML | processed version linked in the HumanML3D repository | `python data/prepare_kit_ml.py --input-root <KIT-ML> --output-root datasets` |
| Motion-X++ | [IDEA-Research/Motion-X](https://github.com/IDEA-Research/Motion-X), [Hugging Face](https://huggingface.co/datasets/YuhongZhang/Motion-Xplusplus) | `python data/prepare_motion_xpp.py --input-root <Motion-X++> --output-root datasets` |

If the prepared data is not in `./datasets`, pass its folder with `--data-root` or `$FJTOK_DATA_ROOT` to the
other scripts. `prepare_motion_xpp.py` needs `python -m spacy download en_core_web_sm`.

## Input layout

```
<HumanML3D> and <KIT-ML>             <Motion-X++>
├── new_joint_vecs/<id>.npy          ├── motion/motion_generation/new_joint_vecs/<subset>/<id>.npy
├── texts/<id>.txt                   ├── text/semantic_label/<subset>/<id>.txt
├── Mean.npy, Std.npy                └── Mean.npy, Std.npy (computed on the train split if missing)
└── train.txt, val.txt, test.txt
```

## Datasets

| | Frame rate | Joints | Features | Minimum length | Train / val / test |
| :--- | :---: | :---: | :---: | :---: | :---: |
| HumanML3D | 20 fps | 22 | 263 | 40 frames | 23,384 / 1,460 / 4,384 |
| KIT-ML | 12.5 fps | 21 | 251 | 24 frames | 4,888 / 300 / 830 |
| Motion-X++ | 30 fps | 52 | 623 | 40 frames | 18,525 / 1,158 / 3,472 |
| Motion-X++, body only | 30 fps | 22 | 263 | 40 frames | the same clips |

HumanML3D and KIT-ML use the official splits, counted before the clips below the minimum length are
removed. `splits/motion_xpp_{train,val,test}.txt` are the fixed splits of the 23,155 Motion-X++ clips with a
caption and at least 40 frames in the subsets `animation`, `haa500`, `humman`, `idea400`, `kungfu`, `music`
and `perform`. They were drawn at random at the level of clips (80/5/15, seed 3407).

The features of the 22 body joints are a slice of the 52-joint features:

```
           root    ric      rot        vel        contact
52 joints  0:4     4:157    157:463    463:619    619:623
22 joints  0:4     4:67     157:283    463:529    619:623
```

## Evaluators

The training of FJ-Tok and all evaluations need the pretrained text-motion evaluators and the GloVe vectors.
The evaluator of HumanML3D is also used for 22-joint Motion-X++. The evaluators of HumanML3D and KIT-ML and
the GloVe vectors are downloaded with the scripts of MoMask, which need `gdown` and `unzip`:

```bash
cd reference/MoMask
mkdir -p checkpoints/t2m checkpoints/kit
bash prepare/download_evaluator.sh
bash prepare/download_glove.sh
cd ../..
for d in t2m kit; do
    mkdir -p datasets/evaluators/$d
    cp -r reference/MoMask/checkpoints/$d/text_mot_match reference/MoMask/checkpoints/$d/Comp_v6_KLD005 datasets/evaluators/$d/
done
cp -r reference/MoMask/glove datasets/
```

The evaluator of 52-joint Motion-X++ comes from [OpenTMA](https://github.com/LinghaoChan/OpenTMA). Download the
checkpoints listed there under "Pretrained Checkpoints Used in the Evaluation" and copy `t2m/motionx/vector_623`
to `datasets/evaluators/motionx/`. The final layout:

```
datasets/
├── evaluators/
│   ├── t2m/
│   │   ├── text_mot_match/model/finest.tar
│   │   └── Comp_v6_KLD005/meta/{mean,std}.npy
│   ├── kit/                          same layout as t2m
│   └── motionx/vector_623/           for 52-joint Motion-X++
│       ├── text_mot_match/model/finest.tar
│       └── Decomp_SP001_SM001_H512/meta/{mean,std}.npy
└── glove/our_vab_{data.npy,idx.pkl,words.pkl}
```
