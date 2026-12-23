# Asymmetric Duos: a reproduction and an extension

Project in DD2610. We reproduce [*Asymmetric Duos: Sidekicks Improve Uncertainty*](assets/asymmetric-duos-paper.pdf) (Zhou, Shelhamer and Pleiss, NeurIPS 2025) twice, and then extend it.

**The idea of the paper:** an image classifier can be confidently wrong. The paper pairs a large *base* model with a much smaller *sidekick* and averages their outputs, with two weights fitted on validation data. This *Duo* should know better when it is wrong, for a small extra cost.

| Part | Question | How |
|---|---|---|
| [**Part A**](partA/README.md) | Do the results hold when we run the authors' code? | The authors' released code, with our own fine-tuned models |
| [**Part B**](partB/README.md) | Is the paper enough to reproduce the method? | An LLM wrote all code from the paper alone, without seeing the authors' code |
| [**Extension**](extension/adaptive_temps/README.md) | Does it help to adapt the Duo to each image? | "Dynamic Duos", a direction the authors suggest, built on the outputs of Part A |

## Results

### Parts A and B: the uncertainty claims hold, the accuracy claims only partly

The table shows how much a Duo changes each measure compared with its base model alone: the mean change, and how many Duos improve. It only includes Duos whose sidekick costs at least 10% of the base's compute, because that is where the paper claims consistent accuracy gains.

| Test set | Measure | Paper | Part A | Part B |
|---|---|---|---|---|
| **Caltech-256** | Accuracy ↑ | +0.36 (35 of 36) | +0.39 (10 of 10) | +0.33 (7 of 10) |
| | AUROC ↑ | +0.35 (31 of 36) | +0.00 (4 of 10) | +0.28 (7 of 10) |
| | AURC ↓ | (36 of 36) † | −0.05 (10 of 10) | −0.06 (10 of 10) |
| | SAC@98 ↑ | +1.00 (36 of 36) | +0.70 (10 of 10) | +0.51 (8 of 10) |
| **ImageNet** | Accuracy ↑ | +0.20 (32 of 36) | **+0.01 (4 of 10)** | **+0.05 (4 of 10)** |
| | AUROC ↑ | +0.93 (36 of 36) | +1.07 (10 of 10) | +1.21 (10 of 10) |
| | AURC ↓ | −0.39 (36 of 36) | −0.54 (10 of 10) | −0.57 (10 of 10) |
| | SAC@98 ↑ | +14.71 (36 of 36) | +16.53 (10 of 10) | +21.71 (10 of 10) |
| **ImageNetV2** | Accuracy ↑ | +0.40 (30 of 36) | **+0.08 (6 of 10)** | **+0.13 (5 of 10)** |
| | AUROC ↑ | +0.94 (34 of 36) | +1.33 (10 of 10) | +1.41 (10 of 10) |
| | AURC ↓ | −0.89 (36 of 36) | −1.30 (10 of 10) | −1.38 (10 of 10) |
| | SAC@98 ↑ | +0.58 (34 of 36) | +15.33 (10 of 10) | +15.79 (10 of 10) |

*All changes are in percentage points, averaged over the same two base models. The paper gives these results only as plots, so we measured its values in Figures 11 and 14 of the PDF. The method gives the same values as the few exact numbers in the authors' notebooks.*

*† The axis labels in this plot are too rounded to give an exact change.*

* **Uncertainty reproduces:** on ImageNet and ImageNetV2, every Duo here improves AUROC, AURC and SAC@98, by at least as much as in the paper on average. On Caltech-256, AURC improves for every Duo, but AUROC is mixed.
* **Accuracy reproduces only on Caltech-256.** On ImageNet and ImageNetV2 the paper sees small but consistent gains, and we see almost none. Our sidekicks are all ResNets, while the paper uses many model families, which may explain the difference.
* **SAC@98 on ImageNetV2 differs most.** The base models start at almost 0 there, and we get much larger gains than the paper. We did not investigate why.
* **Parts A and B agree** although they share no code. So the paper describes its method well enough to rebuild it, apart from [some details we had to choose ourselves](partB/docs/paper-gaps.md).

The base models alone show how close our starting point is to the paper's:

| Base model alone | | Accuracy (%) ↑<br/>Paper / A / B | AURC (%) ↓<br/>Paper / A / B |
|---|---|---|---|
| **ConvNeXt-Base** | Caltech-256 | 93.55 / 93.18 / 92.31 | 0.65 / 0.68 / 0.79 |
| | ImageNet | 84.08 / 84.08 / 84.09 | 4.67 / 4.68 / 4.73 |
| | ImageNetV2 | 73.59 / 73.59 / 73.58 | 10.72 / 10.72 / 10.75 |
| **CLIP ViT-B/16** | Caltech-256 | 95.40 / 95.67 / 94.88 | – / 0.51 / 0.40 |
| | ImageNet | 86.22 / 86.20 / 85.51 | 3.76 / 3.76 / 3.86 |
| | ImageNetV2 | 76.36 / 76.37 / 75.72 | 8.49 / 8.49 / 8.68 |

On ImageNet and ImageNetV2, Part A uses the same pretrained models as the paper and gets the same values. On Caltech-256 we fine-tuned the models ourselves, with a smaller search. Part B chose another version of the CLIP ViT-B/16.

![AURC of the base models and the Duos, in Part A and in the paper](partA/comparison/compare_AURC.png)

More: [all four measures next to the paper's figures](partA/comparison/compare_all.png) and [Part B's claim-by-claim review](partB/docs/results-review.md).

### Extension: adapt how sure the Duo is, not which model it trusts

The two weights of a Duo can be written as a *split* (which model to trust) and a *scale* (how sure to be). We let a small function set them for each image.

**Accuracy does not improve, and NLL and ECE hardly change.** A new scale can never change the predicted class. A new split can, but it adds at most 0.04 percentage points of accuracy. **What improves is the ranking:** with a per-image scale, the Duo is better at telling which of its predictions to trust. The table compares the paper's fixed (*static*) Duo with that version, averaged over our 12 Duos:

| Static Duo → per-image scale | Caltech-256 | ImageNet | ImageNetV2 |
|---|---|---|---|
| Accuracy (%) ↑ | 94.77 → 94.77 | 85.13 → 85.13 | 75.03 → 75.03 |
| NLL ↓ | 0.211 → 0.210 | 0.573 → 0.565 | 1.070 → 1.059 |
| ECE (%) ↓ | 0.99 → 0.90 | 2.65 → 2.51 | 6.80 → 7.35 |
| **AURC (%) ↓** | 0.54 → 0.52 | **3.70 → 3.38** | **8.36 → 7.75** |
| **AUROC (%) ↑** | 93.97 → 94.10 | **86.95 → 87.83** | **84.65 → 85.71** |
| **SAC@98 (%) ↑** | 92.68 → 92.78 | **50.76 → 55.39** | **13.93 → 28.82** |

![Change in AURC when the split, the scale or both are set for each image](extension/presentation/figures/2_extension_result.png)

* **AURC falls by about 9% on ImageNet and 7% on ImageNetV2**, for all 12 Duos. On Caltech-256 the gain is small and uncertain. A per-image split hardly helps.
* **The AURC gain does not need the sidekick:** on ImageNet and ImageNetV2, the base alone with a per-image scale does equally well. The sidekick still gives better probabilities (lower NLL).
* **Calibration gets worse under distribution shift:** on ImageNetV2, ECE rises by about 0.5 percentage points.

## What we tested

| | |
|---|---|
| **Base models** | ConvNeXt-Base, CLIP ViT-B/16 |
| **Sidekicks** | ResNet-10t, -18, -50, -101, -152 and -200d: from 6% to 100% of the base's compute |
| **Caltech-256** | Transfer to a new task: we fine-tuned all eight models |
| **ImageNet** | Pretrained models: 2,500 validation images to fit the weights, 47,500 to test |
| **ImageNetV2** | Distribution shift: the ImageNet models and weights, without refitting |

This is a subset of the paper, which also uses iWildCam, two more bases and many more sidekicks. The parts differ in two ways: Part B chose another version of the CLIP ViT-B/16 (`laion2b_ft_in1k`, Part A uses `laion2b_ft_in12k_in1k`), and each part has its own Caltech-256 split and fine-tuning runs. Compare each Duo with its own base, not the parts with each other.

## Which notebook trained which models

Only Caltech-256 needs training. Each part trained its own eight models:

| Part | Notebook | Models | Hardware |
|---|---|---|---|
| A | [`local_3080.ipynb`](partA/training/local_3080.ipynb) | ConvNeXt-Base, CLIP ViT-B/16, ResNet-18, ResNet-152 | RTX 3080 |
| A | [`kaggle_resnet10t_resnet200d.ipynb`](partA/training/kaggle_resnet10t_resnet200d.ipynb) | ResNet-10t, ResNet-200d | Kaggle, T4 ×2 |
| A | [`kaggle_resnet50_resnet101.ipynb`](partA/training/kaggle_resnet50_resnet101.ipynb) | ResNet-50, ResNet-101 | Kaggle, T4 ×2 |
| B | [`01_lpft.ipynb`](partB/notebooks/local_rtx3080/01_lpft.ipynb) | All eight | RTX 3080 |

These notebooks produced the results:

| Part | Notebook |
|---|---|
| A | [`kaggle_duo_evaluation.ipynb`](partA/kaggle_duo_evaluation.ipynb) |
| B | [`02_inference.ipynb`](partB/notebooks/local_rtx3080/02_inference.ipynb), then [`03_analysis.ipynb`](partB/notebooks/local_rtx3080/03_analysis.ipynb) |
| Extension | [`run_dynamic_duos.ipynb`](extension/adaptive_temps/run_dynamic_duos.ipynb) |

## Repository

```
assets/                   the paper and an overview image
partA/
  original_code/          the authors' released code, unchanged
  training/               the notebooks that trained Part A's models
  comparison/             our figures next to the paper's
  duo-evaluation-rerun/   a second run of the Duo evaluation, as a check
partB/
  duos/, tests/           the code the LLM wrote, and its tests
  notebooks/, results/    the notebooks we ran, and their results
  docs/                   isolation rules, prompts, sources and reports
extension/
  adaptive_temps/         code, notebook, results and explanation of the method
  presentation/           figures for the presentation
```

**Running the code:** each part has its own instructions and packages, see the README in its folder.

**Models and outputs** are too large for GitHub. They are on Hugging Face in [`dd2610-asymmetric-duos/DD2610`](https://huggingface.co/datasets/dd2610-asymmetric-duos/DD2610), where you need to request access. `partA/` and `partB/` there hold the trained models, the logits and the evaluation, and `extension/` holds the raw results of the extension.

**Other branches** keep the work as it was done. `partB-LLM` is the isolated setup the LLM worked in. The Kaggle notebooks download their code from `partA` and the `partA-kaggle-*` branches, so keep those.

## Terms

| Term | Meaning |
|---|---|
| **Logits** | The raw scores a model gives each class, before they become probabilities |
| **Temperature** | A number that the logits are divided by, which makes the model more or less confident |
| **AUROC** ↑ | How well the confidence separates correct predictions from errors: 50% is chance, 100% is perfect |
| **AURC** ↓ | Area under the risk–coverage curve: the error rate on the most confident images, averaged over how many images are kept |
| **SAC@98** ↑ | Coverage at 98% accuracy: the share of images the model can keep, starting with the most confident, while being right on 98% of them |
| **NLL** ↓ | Negative log-likelihood: how little probability the model gives the correct class |
| **ECE** ↓ | Expected calibration error: the gap between how confident the model is and how often it is right |

The code in `partA/original_code/` is from the [authors' repository](https://github.com/timgzhou/asymmetric-duos) (MIT licence according to its README).
