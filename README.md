# daml-aitp-indoor-challenge
# DAML AITP Fall 26 Challenge: indoor scene classification

Notebook: `notebook1529603a0d.ipynb`

The notebook classifies indoor scene images into 67 classes. It fine-tunes ImageNet-pretrained ResNet50, ConvNeXt-Tiny and EfficientNetV2-S models, then compares single models and weighted ensembles on a stratified 20% validation split.

> **Before submitting:** replace every `TODO` in this file. Run the cell under [Filling in versions and checksums](#filling-in-versions-and-checksums) at the end of the notebook to get the missing versions and hashes.

## Team

| | |
|---|---|
| Team name | Team 06 |
| Members | Patrick Shi, Joel Ihm |

## Final submission

| | |
|---|---|
| Submitted file | `submission (2).csv` |
| Kaggle submission ID or timestamp |  |
| Public leaderboard score | TODO |

The notebook writes three submission files. Only one of them was submitted:

| File | Written by | Model |
|---|---|---|
| `submission.csv` | Part 6.2 (cell 31), overwritten by Part 11 | Single ResNet50 (baseline) |
| `submission.csv` | Part 11.1 (cell 52) | Weighted geometric ensemble of the six original models |
| `recovery/submission.csv` | Part 13.4 (cell 58) | Single ConvNeXt-Tiny at 384×384 |

## Environment

| Component | Version |
|---|---|
| Platform | Kaggle notebook, Docker image `28755`, NVIDIA Tesla T4 GPU |
| Python | 3.13.16 |
| torch | 2.11.0 |
| torchvision | 0.26.0 |
| numpy | 2.1.3 |
| pandas | 2.3.3 |
| scikit-learn | 1.6.1 |

The Python version comes from the notebook metadata and the package versions from `pip freeze`.

## Reproducibility

- **Random seed:** `42`. It is used for `random`, `numpy`, `torch` and `torch.cuda`, for the train/validation split, and for the 5-fold calibration split in Part 10.
- **Deterministic cuDNN:** `torch.backends.cudnn.deterministic = True` and `benchmark = False` in every training run.
- **Validation split:** stratified, `test_size=0.2`, giving 4,261 training and 1,066 validation images.
- **Known limitation:** the exact augmentation used for Experiment 3 (`augmentation`) was not saved. The notebook uses a reconstruction (`original_augmented_transform`), so retraining that model may not reproduce its checkpoint exactly.

## How to run

1. **Create the notebook.** On Kaggle, open **Create → New Notebook → File → Import Notebook** and upload `notebook1529603a0d.ipynb`.
2. **Attach the competition data.** Under **Add Input**, add the `daml-aitp-fall-26-challenge` competition. The notebook expects it at `/kaggle/input/competitions/daml-aitp-fall-26-challenge`. If it is mounted elsewhere, cell 1.2 finds it automatically.
3. **Turn on the GPU and internet.** Under **Settings**, set **Accelerator** to **GPU T4** and turn **Internet** on. Internet is needed to download the pretrained weights unless you attach them as a dataset (see [Pretrained weights](#pretrained-weights)).
4. **Choose whether to retrain or use saved checkpoints.**
   - **Saved checkpoints (default):** attach the dataset holding the trained weights (see [Trained weights](#trained-weights)) and leave `RUN_TRAINING = False` in cell 1.1. Parts 6, 9 and 10 read checkpoints from `/kaggle/working`, so copy them there first:
     ```bash
     cp /kaggle/input/<checkpoint-dataset>/*.pth /kaggle/working/
     ```
   - **Retrain:** set `RUN_TRAINING = True` in cell 1.1 and **delete cells 9 and 10** first. Cell 9 redefines `build_model` with one argument, which breaks `run_experiment` with a `TypeError`. Retraining all six models takes about 26 minutes on a T4.
5. **Run all cells.** Use **Run All**. The parts do the following:

   | Part | What it does | Main outputs in `/kaggle/working` |
   |---|---|---|
   | 1 | Loads data, encodes labels, makes the split, builds data loaders | `class_mapping.json`, `train_split.csv`, `val_split.csv` |
   | 2–3 | Builds models and defines training and evaluation | none |
   | 4 | Trains Experiments 1–6 (only if `RUN_TRAINING = True`) | `<name>.pth`, `<name>_results.csv` |
   | 5 | Compares experiments and plots learning curves | `experiment_results.csv`, `experiment_comparison.csv`, `learning_curves.png`, `accuracy_comparison.png` |
   | 6 | Predicts with the best single ResNet | `submission.csv` |
   | 8–9 | Audits errors, top-k accuracy, confusion matrices and ensembles | `audit_predictions.npz`, `audit_topk.csv`, `audit_class_recall.csv`, `audit_confusion_matrices.png`, `ensemble_results.csv` |
   | 10 | Tests calibration, pooling and flip TTA on the ensemble | `part10/inference_comparison.csv`, `part10/selected_recipe.json` |
   | 11 | Writes the weighted geometric ensemble submission | `submission.csv`, `final_inference_recipe.json` |
   | 13.1–13.3 | Defines advanced experiments 11–22 (never run) | none |
   | 13.4 | Trains ConvNeXt-Tiny at 384×384 and predicts (about 8 minutes) | `recovery/convnext384.pth`, `recovery/training_results.csv`, `recovery/submission.csv` |

6. **Download the outputs.** Use the links printed by the last cell, or the **Output** tab of the notebook.

## Trained weights

| Checkpoint | Architecture | Best validation accuracy | SHA-256 | Download link |
|---|---|---|---|---|
| `baseline.pth` | ResNet50, frozen backbone | 77.20% | TODO | TODO |
| `finetune.pth` | ResNet50, `layer4` fine-tuned | 76.27% | TODO | TODO |
| `augmentation.pth` | ResNet50, fine-tuned and augmented | 76.27% | TODO | TODO |
| `regularized.pth` | ResNet50, label smoothing, cosine LR | 76.45% | TODO | TODO |
| `convnext.pth` | ConvNeXt-Tiny, 224×224 | 81.05% | TODO | TODO |
| `efficientnet.pth` | EfficientNetV2-S, 224×224 | 77.11% | TODO | TODO |
| `recovery/convnext384.pth` | ConvNeXt-Tiny, 384×384 | 83.77% | TODO | TODO |

The links must be accessible to the instructor, for example a private Kaggle dataset shared with them or a shared Google Drive folder.

## Pretrained weights

All pretrained weights are the official torchvision ImageNet-1K checkpoints. The hex string at the end of each filename is the start of the file's SHA-256 hash, which the notebook checks when it loads the weights.

| Architecture | torchvision weights enum | URL |
|---|---|---|
| ResNet50 | `ResNet50_Weights.IMAGENET1K_V2` | https://download.pytorch.org/models/resnet50-11ad3fa6.pth |
| ConvNeXt-Tiny | `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` | https://download.pytorch.org/models/convnext_tiny-983f1562.pth |
| EfficientNetV2-S | `EfficientNet_V2_S_Weights.IMAGENET1K_V1` | https://download.pytorch.org/models/efficientnet_v2_s-dd5fe13b.pth |

Part 13.1 also references ConvNeXt-Base and Swin-V2-T weights, but those experiments were never run.

No external code beyond PyTorch, torchvision, scikit-learn, SciPy, NumPy, pandas, Pillow and Matplotlib was used.

## Experiment summary

Through this project, we learned how to systematically conduct ML experiments and evaluate the efficacies of our results. Through debugging and testing, we were introduced to new concepts such as fine-tuning, data augmentation, ensembling, and patience in early stopping, understanding how these factors affect overfitting and generalization. We also learned how to audit our experiments to idefntify signs of overfitting, patterns of misclassification, and complementary strengths across models.
### Validation results

Accuracy on the 1,066-image validation split:

| Experiment | Model | Best epoch | Top-1 | Top-5 |
|---|---|---|---|---|
| 1. Baseline | ResNet50, frozen backbone | 9 | 77.20% | 95.40% |
| 2. Fine-tune | ResNet50, `layer4` unfrozen | 4 | 76.27% | 94.84% |
| 3. Augmentation | ResNet50, fine-tuned and augmented | 4 | 76.27% | 95.31% |
| 4. Regularized | ResNet50, label smoothing, cosine LR, early stopping | 10 | 76.45% | 94.00% |
| 5. ConvNeXt | ConvNeXt-Tiny, 224×224 | 5 | 81.05% | 97.65% |
| 6. EfficientNet | EfficientNetV2-S, 224×224 | 7 | 77.11% | 95.12% |
| Ensemble (arithmetic) | All six, weights 1/1/1/1/4/2 | — | 82.18% | 97.84% |
| Ensemble (geometric) | All six, weights 1/1/1/1/4/2 | — | 82.93% | 97.75% |
| 13.4. ConvNeXt 384 | ConvNeXt-Tiny, 384×384 | 6 | 83.77% | — |

The ensemble weights and the pooling method were chosen on this same validation split, so the ensemble accuracies are likely somewhat higher than the true test accuracy.

The classes the models found hardest were `museum`, `deli` and `children_room`. The most common confusions were `concert_hall` → `auditorium`, `deli` → `bakery` and `bookstore` → `library`.

## AI-assistance disclosure

ChatGPT 6.2 Astra was used as assistance in the process of developing this notebook.

## Member contributions

| Member | Contributions |
|---|---|
| Both team members contributed equally to implementation, experimentation, debugging, and analysis for this project. | TODO |

## Filling in versions and checksums

Run this cell at the end of the notebook. Copy its output into the [Environment](#environment) and [Trained weights](#trained-weights) tables.

```python
import hashlib, sys
from pathlib import Path
import numpy, pandas, sklearn, torch, torchvision

print("Python      ", sys.version.split()[0])
for module in (torch, torchvision, numpy, pandas, sklearn):
    print(f"{module.__name__:<12}", module.__version__)

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

root = Path("/kaggle/working")
names = ["baseline", "finetune", "augmentation", "regularized", "convnext", "efficientnet"]
for path in [root / f"{n}.pth" for n in names] + [root / "recovery" / "convnext384.pth"]:
    print(path.relative_to(root), sha256(path) if path.is_file() else "MISSING")
```

