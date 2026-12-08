# Extension · Dynamic Duos

This branch (`extension-dynamic-duo`) builds on Part A below. The goal is a Duo that weights base and sidekick **per image** and beats the static Asymmetric Duo. Everything uses the logits Part A saved on Hugging Face (`partA/logits/`), so the comparison is against Part A's results on the same test images.

| Step | Notebook | Output on Hugging Face |
|---|---|---|
| 1 · Oracle headroom | [`kaggle_dynamic_duo_oracle.ipynb`](kaggle_dynamic_duo_oracle.ipynb) | `partB/extension/oracle/` |

**Oracle headroom:** upper bounds that use the true labels, so nothing can reach them. They show how much a per-image weighting could gain at most, in *who to trust* (oracle split: accuracy, NLL) and in *how sure* (optimal ranking: AURC), for every Duo, one selected Duo in detail, and the whole model pool. The static Duo is rebuilt from the saved logits and temperatures and checked against Part A's metric files.

---

# Part A · Reproduction with the authors' code

Part A reproduces *Asymmetric Duos: Sidekicks Improve Uncertainty* (NeurIPS 2025) on Caltech-256 and ImageNet with the authors' released code. The code in [`original_code/`](original_code) is the authors' release, **unchanged**. The notebooks only call its scripts and add what the release is missing: data downloads, config files and our reduced tuning protocol.

## How it fits together

The work is split over two Kaggle notebooks, joined by our Hugging Face repo [`dd2610-asymmetric-duos/DD2610`](https://huggingface.co/datasets/dd2610-asymmetric-duos/DD2610):

```mermaid
flowchart LR
    T["kaggle_training_template.ipynb<br/>one run per group member"] -->|"ff.pth, lp.pth, compute_time.txt"| HF[("Hugging Face<br/>partA/models/&lt;model&gt;/")]
    HF -->|"all eight ff.pth"| E["kaggle_duo_evaluation.ipynb<br/>run once"]
    E -->|"logits"| L[("Hugging Face<br/>partA/logits/&lt;model&gt;/")]
    E -->|"metrics, figures"| R[("Hugging Face<br/>partA/evaluation/")]
```

1. **Training** is split between group members: each runs the training notebook for their own models. Every finished model is uploaded to `partA/models/<model>/`.
2. **Evaluation** runs once, when all eight models are on Hugging Face. It downloads the final weights and runs the authors' evaluation scripts in order.

The notebooks share no state, only files on Hugging Face. Each notebook recreates the data splits with the authors' loaders, which use a fixed seed (42), so training and evaluation see the same train/val/test split.

## Notebook 1 · [`kaggle_training_template.ipynb`](kaggle_training_template.ipynb)

Fine-tunes the models you list on Caltech-256 with the authors' `train/hp_tune.py`, LP → FT:

| Section | What it does |
|---|---|
| First cell | You fill in `RUN` (a name), `MODELS` (models and batch sizes) and the learning-rate grid |
| 0 · Code and environment | Clones this branch, restores earlier results of the run from Hugging Face, installs packages |
| 1 · Data | Downloads Caltech-256 and checks the split sizes (train 21,424 · val 4,591 · test 4,592) |
| 2 · Training config | Writes `caltech256.yaml` (missing from the release) and checks that one FT step fits in GPU memory |
| 3 · LP → FT | Runs `hp_tune.py` for each model: **linear probe** (LP, head only, 8 epochs), then **full fine-tuning** (FT, all layers, 16 epochs) from the best LP checkpoint. The best FT trial by validation accuracy is kept |

**Results:**
* **The run:** everything goes to `partA/runs/<RUN>/` (checkpoints, configs, Ray logs), uploaded every 15 minutes and after each model. If Kaggle stops the session (12 h limit), running the notebook again continues where it stopped.
* **Each finished model:** goes to `partA/models/<model>/` as `ff.pth` (final weights), `lp.pth` (linear probe weights) and `compute_time.txt` (device, LP and FT GPU hours).

**How the grid gets in without changing the code:** `hp_tune.py` draws its search space with `tune.loguniform` and starts it with `tune.run`. The notebook swaps those two Ray functions before running the script in the same kernel, so the script runs our grid instead of its random search.

## Notebook 2 · [`kaggle_duo_evaluation.ipynb`](kaggle_duo_evaluation.ipynb)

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

The paper (Appendix A.2) gives LP 8 epochs, FT 16 epochs, batch size 128, AdamW, linear warm-up then cosine annealing, and a search over learning rate [1e-6, 3e-4] and weight decay [1e-8, 1e-5]. It gives no search method, no number of trials and no LP learning-rate range. To fit our compute, we chose the following:

| Setting | Paper / authors' code | Ours |
|---|---|---|
| Search | Random search, 12 FT trials (README) | Grid of 4 learning rates per stage, each run once |
| LP learning rates | not in the paper; code searches [1e-4, 1e-2] | 1.4e-3, 1.8e-3, 2.5e-3, 3.4e-3 |
| FT learning rates | [1e-6, 3e-4] | 3.7e-5, 5.9e-5, 9.4e-5, 1.5e-4 |
| FT weight decay | searched in [1e-8, 1e-5] | fixed at 1e-6 |
| Warm-up / ASHA grace period | not given | 2 epochs / 4 epochs |
| Batch size | 128 | 128; ResNet-200d 32 (128 doesn't fit on a T4), with learning rates scaled by √(32/128) |
| Hardware | NVIDIA L40S | Kaggle T4 ×2 |

The grids come from the validation results of a ResNet-18 sweep on the `partA-3080` branch. Its `LR_PATTERN.md` also found no measurable effect of weight decay between 1.7e-8 and 3e-6. No test results were used to choose any setting.

## Known differences in the authors' code (reported, not changed)

* **No augmentation on Caltech-256:** the Caltech loader (`load_data/datasets.py`) sets the transform on one dataset object shared by train, val and test. The test transform therefore wins, and training gets no RandAugment, although paper A.2 says RandAugment is used in FT. The splits stay separate, so nothing leaks between them.
* **Duo confidence:** for `temperature_weighted`, `5_evaluate_duo_predictions.py` scores the Duo's probability at the *base model's* predicted class. Paper §3.1 uses the Duo's *own* predicted class. Accuracy is unaffected, but the uncertainty metrics can differ.
* **Evaluation preprocessing:** `1_single_model_prediction.py` builds torchvision models with their `DEFAULT` weights' preprocessing. For ResNet-50/101/152 that is V2 (resize 232), while we fine-tuned from V1 (resize 256).

## Branches

| Branch | Content |
|---|---|
| `partA` (this one) | The two notebooks and this README |
| `partA-kaggle-10t-200d` | Training run for ResNet-10t and ResNet-200d |
| `partA-kaggle-50-101-152` | Training run for ResNet-50, -101 and -152 |
| `partA-3080` | ResNet-18 sweep on a local RTX 3080 and `LR_PATTERN.md`. Adapts `hp_tune.py`, `datasets.py` and `transforms.py` to the local machine |
| `original_code` | The authors' release as we received it |

## Running it

Both notebooks run on Kaggle with *GPU T4 ×2* and Internet on, and need two secrets under *Add-ons → Secrets*:
* **`GH_TOKEN`:** read access to this repo.
* **`HF_TOKEN`:** write access to our Hugging Face repo. For evaluation, it also needs access to the gated `ILSVRC/imagenet-1k`.

Run with *Save Version → Save & Run All*, so the notebook keeps running with the browser closed.
