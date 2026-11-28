<!-- PAI-SG-LINKS:BEGIN -->
## Project Links

- [Project Portal](https://statera-workshop.github.io/#repo-ssl_contrastive_simclr)
- [Statera Workshop Portal](https://statera-workshop.github.io/)
<!-- PAI-SG-LINKS:END -->

# SSL_Contrastive_SimCLR

**SimCLR self-supervised pre-training of ResNet-18 on FashionLetters36 - PAI-SG SSL**

Part of the *Physical AI* reference series of the **Statera Working Group**. One algorithm (contrastive) of the
SSL comparison in [SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36); semi-supervised follow-up in [SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36).

## Method

NT-Xent (temperature 0.2), projector 512-2048-256, LARS lr 0.4, wd 1e-4, symmetric augmentation (brightness / contrast 0.8, blur 0.5).

**Common setup** (identical for the six SSL repositories; full protocol and the cross-method comparison:
[SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36)). ResNet-18 with the ImageNet stem (= the CenterNet ResNet-18; `torchvision` keys = `CenterNet.net.*`),
pre-trained on the 4,096 FashionLetters36 train images without labels or boxes. Two 96 x 96 views per sample, each
a RandomResizedCrop of one 128-256 px region of a 608 x 608 image; no horizontal flip (letters are not
mirror-invariant); grayscale input x / 255 as 3 channels, no mean / std; batch 256, warmup 10 epochs then cosine,
fp32, seed 777; 1 epoch = 32,768 samples. Recipes from the solo-learn CIFAR configs.

**Evaluation.** Representation: Crop36 (26,716 / 6,699 object crops, 36 classes), kNN (k 20) and linear probe
after re-estimating BN statistics on the train crops (labels unused). Detection: CenterNet on FL36 (36 classes),
the series protocol of [OD_Image_1-Stage_CenterNet](https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet) v1.1 (Adam 1e-4, effective
batch 8, PreciseBN, last epoch, test mAP50); only the backbone initialisation differs.
From-scratch CenterNet reference: 30 epochs 0.611 / 0.609 (public baseline 0.644), 90 epochs 0.862 / 0.859.

## Results (FashionLetters36)

| Backbone | Crop36 kNN (BN re-est.) | Linear probe top-1 |
| --- | --- | --- |
| random init (reference) | 0.642 | 0.605 |
| 50 epochs, RTX 4070 | 0.844 | 0.890 |
| 50 epochs, GTX 1060 | 0.838 | 0.888 |
| 200 epochs | 0.871 | 0.902 |

**CenterNet, 100 % labels, 30 epochs (test mAP50):** 50 epochs, SSL seeds 777 / 778 / 779: 0.701 / 0.649 / 0.695 (mean 0.682); 200 epochs: 0.701.

### Label efficiency (CenterNet mAP50, step-matched labeled subsets)

| Init | Budget | 1 % | 5 % | 10 % | 25 % | 100 % |
| --- | --- | --- | --- | --- | --- | --- |
| from scratch | 30 ep | 0.139 | 0.463 | 0.564 | 0.583 | 0.611 |
| from scratch | 90 ep | 0.131 | 0.605 | 0.725 / 0.720 | 0.814 | 0.862 / 0.859 |
| SimCLR 200 | 30 ep | 0.241 | 0.561 | 0.638 | 0.679 | 0.701 |

Clearly better than from-scratch at the 30-epoch budget (+0.07 to +0.10 at 100 % labels) but below the redundancy-reduction methods (Barlow Twins, VICReg), and the most seed-sensitive of the three (range 0.052). Best of all methods at 1 % labels and 30 epochs (0.241).

## Weights

Release `v1.0` (torchvision ResNet-18 keys, `fc` removed, SHA-256 in `SHA256SUMS.txt`):

- `ssl_simclr_e50_backbone.pth`
- `ssl_simclr_e50_s778_backbone.pth`
- `ssl_simclr_e50_s779_backbone.pth`
- `ssl_simclr_e200_backbone.pth`

```python
import torch, torchvision
m = torchvision.models.resnet18(weights=None); m.fc = torch.nn.Identity()
m.load_state_dict(torch.load("ssl_simclr_e200_backbone.pth", weights_only=True))   # strict
# input: grayscale x / 255 repeated to 3 channels, no mean / std
```

## Run

```bash
export PHYSICAL_AI_ROOT=~/SSL_Wave1        # FL36 generated with OD_Image_1-Stage_CenterNet (data_processing_fl36.py)
python code/prep_ssl_data.py               # unlabeled image array + Crop36 (RESULT OK)
python code/ssl_train.py --method simclr --epochs 200 --workers 8 --gate-margin -1 --knn-every 25
python code/final_eval.py                  # kNN / probe with re-estimated BN
# CenterNet: copy code/train_image_centernet_ssl.py and code/train_image_centernet_lab.py into OD_Image_1-Stage_CenterNet
python train_image_centernet_ssl.py --pretrained $PHYSICAL_AI_ROOT/runs/ssl_simclr/backbone_e200.pth
```

`code/` holds the shared Wave 1 code (all SSL methods live in `ssl_train.py` / `ssl_train_ext.py`; this repository's
runs use `--method simclr`). `results/` holds this method's training logs, its CenterNet runs and the
from-scratch baselines. Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md) (solo-learn MIT notice in `licenses/`).
