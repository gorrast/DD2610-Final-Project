# Part A · Reproduction with the authors' code

Part A reproduces *Asymmetric Duos: Sidekicks Improve Uncertainty* (NeurIPS 2025) on Caltech-256 and ImageNet with the authors' released code. The code in [`original_code/`](original_code) is the authors' release, **unchanged**. The runs on the RTX 3080 used an adapted copy of three of its files (see [Training](#training)). The notebooks only call its scripts and add what the release is missing: data downloads, config files and our reduced tuning protocol.

## How it fits together

Training and evaluation are separate notebooks, joined by our Hugging Face repo [`dd2610-asymmetric-duos/DD2610`](https://huggingface.co/datasets/dd2610-asymmetric-duos/DD2610):

```mermaid
flowchart LR
    T["training/<br/>three notebooks, eight models"] -->|"ff.pth, lp.pth, compute_time.txt"| HF[("Hugging Face<br/>partA/models/&lt;model&gt;/")]
    HF -->|"all eight ff.pth"| E["kaggle_duo_evaluation.ipynb<br/>run once"]
    E -->|"logits"| L[("Hugging Face<br/>partA/logits/&lt;model&gt;/")]
    E -->|"metrics, figures"| R[("Hugging Face<br/>partA/evaluation/")]
```

1. **Training** is split over three notebooks in [`training/`](training), on two kinds of hardware. Every finished model is in `partA/models/<model>/`.
2. **Evaluation** runs once, when all eight models are on Hugging Face. It downloads the final weights and runs the authors' evaluation scripts in order.

The notebooks share no state, only files on Hugging Face. Each notebook recreates the data splits with the authors' loaders, which use a fixed seed (42), so training and evaluation see the same train/val/test split.

## Training

These notebooks fine-tuned our eight models on Caltech-256 with the authors' `train/hp_tune.py`: a **linear probe** (LP, head only, 8 epochs), then **full fine-tuning** (FT, all layers, 16 epochs) from the best LP checkpoint. The FT trial with the best validation accuracy is kept.

| Notebook | Models | Hardware |
|---|---|---|
| [`local_3080.ipynb`](training/local_3080.ipynb) | ConvNeXt-Base, CLIP ViT-B/16, ResNet-18, ResNet-152 | Local PC, RTX 3080 (10 GB) |
| [`kaggle_resnet10t_resnet200d.ipynb`](training/kaggle_resnet10t_resnet200d.ipynb) | ResNet-10t, ResNet-200d | Kaggle, T4 ×2 |
| [`kaggle_resnet50_resnet101.ipynb`](training/kaggle_resnet50_resnet101.ipynb) | ResNet-50, ResNet-101 | Kaggle, T4 ×2 |

* **As they were run:** the code and text are kept, so they can mention old names. Only the download step of the Kaggle notebooks has changed: it now gets the same code from `main` instead of the branches we worked on. In the saved output of `local_3080.ipynb`, we removed repeated progress-bar lines and replaced local paths with `<repo>`, `<data>` and `<temp>`. ResNet-152 is planned in the ResNet-50/-101 notebook, but was trained on the RTX 3080.
* **ImageNet:** nothing is trained. ImageNet and ImageNetV2 use the pretrained classifiers.
* **Results:** each folder `partA/models/<model>/` on Hugging Face has `ff.pth` (final weights), `lp.pth` (linear probe weights) and `compute_time.txt` (device and training time).

**Adapted code on the RTX 3080:** [`local_3080.patch`](training/local_3080.patch) holds our changes to `hp_tune.py`, `datasets.py` and `transforms.py`. They add gradient accumulation and bf16 (so the base models fit in 10 GB), continuing an interrupted trial, a progress bar and fixes for Windows. To rerun that notebook, apply the patch from the repository root first:

```
git apply --directory=partA/original_code partA/training/local_3080.patch
```

**The Kaggle notebooks don't change the code:** `hp_tune.py` draws its search space with `tune.loguniform` and starts it with `tune.run`. The notebooks swap those two Ray functions before running the script, so it runs our grid instead of its random search.

## Evaluation · [`kaggle_duo_evaluation.ipynb`](kaggle_duo_evaluation.ipynb)

Builds and evaluates the Duos. Nothing is trained here: a Duo has no head to train. It averages the logits of a large *base* model and a small *sidekick*, each divided by a temperature, and only those two temperatures are fitted, on the validation set.

| Section | Authors' code | Output |
|---|---|---|
| 1 · Configs | | `backbones.csv` (our 8 models with GFLOPs, counted with fvcore) and `duos.csv` (2 bases × 6 sidekicks) |
| 2 · Check Hugging Face for logits | | Copies the logits it finds in `partA/logits/`; lists the models whose logits are missing. `RECOMPUTE_LOGITS = True` treats all as missing |
| 3 · Data | | Caltech-256, ImageNet validation set, ImageNetV2, only if some model's logits are missing |
| 4 · Weights | `train/download_imagenet_models.py` | Caltech: `ff.pth` from Hugging Face. ImageNet: the pretrained weights. Only for missing models |
| 5 · Logits | `1_single_model_prediction.py` | Logits on val, test and ImageNetV2 for missing models, each uploaded to Hugging Face when done |
| 6 · Temperatures | `2_temp_scale.py`, `3_duo_temp_scale.py` | One temperature per model; two per Duo. Reused from Hugging Face, with step 7's metrics, when that dataset's logits weren't recomputed. `RECOMPUTE_RESULTS = True` recomputes them |
| 7 · Metrics | `4_evaluate_predictions.py`, `5_evaluate_duo_predictions.py` | Accuracy, F1, NLL, ECE, AUROC, AURC, SAC for single models and Duos |
| 8 · Figures | `plot_all_datasets` (`plot_2_duos.ipynb`) | The paper's Accuracy, AUROC, AURC and SAC@98 figures against FLOP balance (sidekick ÷ base GFLOPs) |
| 9 · Share | | Configs, temperatures, metrics, figures and labels to `partA/evaluation/`; any logits whose upload failed in step 5 |

**Logits are computed once.** Step 5 is the longest step, about 1–1.5 h for all models, and the only one that needs the images and a GPU. So:
* **Reuse:** step 2 first copies any logits already in `partA/logits/`. Steps 3–5 then only handle models whose logits are missing. With all logits on Hugging Face, the notebook goes straight to the temperatures and finishes in minutes.
* **Saving progress:** step 5 runs the authors' script one model at a time and uploads each model's logits as soon as they're done, so a failed run continues where it stopped.

In `partA/logits/<model>/`, the files are `caltech256_{val,test}.csv` and `imagenet_{val,test,ood_test}.csv`, where `ood_test` is ImageNetV2. Their rows follow the labels in `partA/evaluation/y-prediction/<dataset>/<split>/point_prediction.csv`.

**Figures:** the authors' plotting function, loaded unchanged from `plot_notebooks/plot_2_duos.ipynb`, so the figures look like the paper's. Their notebook can't run as a whole because it reads fixed iWildCam results and uses one fixed base per dataset (Swin-V2-B for Caltech-256), so the notebook prepares our results the way their `plot_0_rename&merge.ipynb` does and passes them in. There is one panel per result set (Caltech-256, ImageNet, ImageNetV2) and base (ConvNeXt-B, ViT-B CLIP).

**Duo modes in the results:**
* `temperature_weighted` is the paper's Duo, with learned weights.
* `logit_average` gives both models equal weight.
* `dictatorial_weighteduncertainty` (UQ only) keeps the base model's prediction and uses the Duo only for the uncertainty.

## Models

| Role | Models |
|---|---|
| Bases | ConvNeXt-Base (torchvision), CLIP ViT-B/16 (`vit_base_patch16_clip_224.laion2b_ft_in12k_in1k`, timm) |
| Sidekicks | ResNet-10t, ResNet-200d (timm); ResNet-18, -50, -101, -152 (torchvision, `IMAGENET1K_V1`) |

## Our protocol vs the paper

The paper (Appendix A.2) gives LP 8 epochs, FT 16 epochs, batch size 128, AdamW, linear warm-up then cosine annealing, and a search over learning rate [1e-6, 3e-4] and weight decay [1e-8, 1e-5]. It gives no search method, no number of trials and no LP learning-rate range. To fit our compute, we used smaller searches, and they differ between the models:

| Model | LP trials | FT trials | How the FT learning rates were chosen | Batch size | Precision |
|---|---|---|---|---|---|
| ConvNeXt-Base | 4 | 6 | Random in [1e-6, 3e-4] | 128 (4 × 32) | bf16 |
| CLIP ViT-B/16 | 4 | 6 | Random in [1e-6, 3e-4] | 128 (2 × 64) | bf16 |
| ResNet-18 | 4 | 12 | Random in [1e-6, 3e-4] | 128 | fp32 |
| ResNet-10t, ResNet-50 | 4 | 4 | Grid | 128 | fp32 |
| ResNet-101 | 4 | 4 | Grid × √(64/128) | 64 | fp32 |
| ResNet-152, ResNet-200d | 4 | 4 | Grid × √(32/128) | 32 | fp32 |

* **Grid, at batch size 128:** LP 1.4e-3, 1.8e-3, 2.5e-3, 3.4e-3; FT 3.7e-5, 5.9e-5, 9.4e-5, 1.5e-4. Each value runs once. Smaller batches scale both grids as shown.
* **Random search:** the authors' own ranges, with LP learning rates in [1e-4, 1e-2] (from their code; the paper gives none).
* **FT weight decay:** searched in [1e-8, 1e-5] for ResNet-18, as in the paper, and fixed at 1e-6 for all other models.
* **Warm-up and ASHA grace period:** 2 and 4 epochs. The paper gives neither.

ResNet-18 was trained first, with the authors' full search. Its validation results gave us the grid for the other sidekicks, and showed no measurable effect of weight decay between 1.7e-8 and 3e-6 ([`LR_PATTERN.md`](training/LR_PATTERN.md)). No test results were used to choose any setting.

## Known differences in the authors' code (reported, not changed)

* **No augmentation on Caltech-256:** the Caltech loader (`load_data/datasets.py`) sets the transform on one dataset object shared by train, val and test. The test transform therefore wins, and training gets no RandAugment, although paper A.2 says RandAugment is used in FT. The splits stay separate, so nothing leaks between them.
* **Duo confidence:** for `temperature_weighted`, `5_evaluate_duo_predictions.py` scores the Duo's probability at the *base model's* predicted class. Paper §3.1 uses the Duo's *own* predicted class. Accuracy is unaffected, but the uncertainty metrics can differ.
* **Evaluation preprocessing:** `1_single_model_prediction.py` builds torchvision models with their `DEFAULT` weights' preprocessing. For ResNet-50/101/152 that is V2 (resize 232), while we fine-tuned from V1 (resize 256).

## Running it

The evaluation notebook and the two Kaggle training notebooks run on Kaggle with *GPU T4 ×2* and Internet on, and use these secrets under *Add-ons → Secrets*:
* **`GH_TOKEN`:** read access to this repo.
* **`HF_TOKEN`:** write access to our Hugging Face repo. For evaluation, it also needs access to the gated `ILSVRC/imagenet-1k`.

Run with *Save Version → Save & Run All*, so the notebook keeps running with the browser closed. They download the code from `partA/original_code/` on `main`. `local_3080.ipynb` has its own setup instructions; run its commands from `partA/`.
