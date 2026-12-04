# Learning the Action, Not the Driver

CVCS5131 project on the [State Farm Distracted Driver Detection](https://www.kaggle.com/c/state-farm-distracted-driver-detection) dataset.
We test whether a ResNet-18 classifies distracted driving better on **unseen drivers** when (1) a driver adversary removes identity from its features (gradient reversal or a confusion loss) and (2) upper-body pose keypoints are fused with the image features. Every configuration is trained from scratch and from ImageNet weights.

![Final model F-I on one frame of an unseen test driver](figures/model.png)

*Figure 1 of the paper. The final model `F-I` (ImageNet ResNet-18, pose fusion and a confusion-loss driver adversary) on one frame of an unseen test driver. Every picture, bar and number is a real output of the model. Built by `figures/make_model_assets.py` and `figures/make_model_figure.py`.*

## Compute budget

| Notebook | GPU-hours | Hardware |
|---|---:|---|
| `distracted_driver.ipynb` (main study) | **5.4** (5.0 training + 0.4 one-time pose extraction) | NVIDIA RTX 5070 Ti Laptop GPU, 12.8 GB VRAM |
| `adversarial_study.ipynb` (companion study, optional) | **12.1** (11.9 logged in Section 19 + 0.18 from the Section 16 `baseline + pose` test runs) | same GPU |
| **Total** | **17.5** | |

All runs used torch 2.11, CUDA 12.8 and mixed precision. The classical baselines add 0.03 CPU-hours. The compute budget section of each notebook (Section 13 in the main study, Section 19 in the companion) breaks the time down by stage. A slower GPU takes proportionally longer.

*Note on Section 19's table.* Because of a logging bug in the committed run, Section 19's summary table reports 11.90 GPU-hours and omits the three `baseline + pose` test runs of Section 16 (`test_first_look.json`). Section 16's saved output shows those runs took 10 min 54 s (about 0.18 GPU-hours), which brings the companion's training time to about 12.1 GPU-hours. The notebook code saves these runs on future executions, and the completed experiments were not rerun.

## Files

| Path | Purpose |
|---|---|
| `distracted_driver.ipynb` | Main study. Produces the paper's results except those of the two sources below |
| `adversarial_study.ipynb` | Companion study that tunes the driver adversary. It chose the confusion-loss settings used in the main study, holds the negative results, and produces the paper's adversary design results (Section 5.5, Table 4) |
| `figures/make_error_decomposition.py` | Splits `F-I`'s final-fold errors into image and pose terms. Produces the decomposition numbers in the paper's Section 6 |
| `figures/` | Scripts that build the paper's table and figures from the saved results (see step 4 below). `figures/common.py` holds the inference model, pose features and Grad-CAM they share with the main notebook |
| `outputs/main/`, `outputs/adversarial/` | Tables and figures written by the two notebooks |
| `outputs/archive_with_flip/` | Earlier main-study run with the horizontal flip. It backs the flip numbers in the paper's Sections 4 and 7 and Section 3 of the main notebook. In that run rung B was the flip, so `B-I` and `B-S` ("+ Semantic flip") are the flip models and `A-I` and `A-S` are the same baselines as now |
| `printout/` | LaTeX paper |
| `pyproject.toml`, `uv.lock`, `requirements.txt` | Environment specification |

Both notebooks are committed with their outputs from the final run, so all results can be read without rerunning anything.

## How to run

**1. Install the environment.** Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Or with pip: `pip install -r requirements.txt`. Both install the CUDA 12.8 build of PyTorch.

**2. Get the data.** The dataset is not in this repo because the Kaggle terms do not allow redistributing it. Accept the [competition rules](https://www.kaggle.com/c/state-farm-distracted-driver-detection/rules), download the data from the [data page](https://www.kaggle.com/c/state-farm-distracted-driver-detection/data), and extract it so this layout exists:

```
data/state-farm-distracted-driver-detection/
├── driver_imgs_list.csv
└── imgs/train/c0 ... c9/*.jpg
```

Only `driver_imgs_list.csv` and `imgs/train/` are used.

**3. Run the notebook.** Open `distracted_driver.ipynb` in Jupyter or VS Code, select the project's `.venv` kernel, and run all cells. Nothing needs to be changed.

- Tables are written to `outputs/main/` and figures to `outputs/main/figures/`.
- The first run caches the resized images and pose keypoints in `cache/`. The pretrained weights are downloaded by `torchvision`, so internet access is needed.
- An interrupted run resumes where it stopped. Set `RESUME = False` in Section 6.3 to retrain everything.

**Optional.** `adversarial_study.ipynb` reads the caches and fold tables from the main study, so run it after `distracted_driver.ipynb`. Its results go to `outputs/adversarial/`.

**4. Rebuild the paper's table and figures.** The first two commands need only the committed CSVs and figures in `outputs/main/`.

```bash
uv run python -m figures.make_ablation_table   # Table 3
uv run python -m figures.make_result_figures   # Figures 2 and 3
uv run python -m figures.make_error_decomposition   # Section 6 image and pose split, needs the main study's caches and final_model_F-I.pt
uv run python -m figures.make_model_assets     # inputs of Figure 1, needs the dataset and final_model_F-I.pt from the main study
uv run python -m figures.make_model_figure     # Figure 1, needs the dataset
```

Copy `figures/model.pdf` to `printout/figures/` after the last command.

**5. Build the paper.** From `printout/`, run `latexmk -pdf main.tex`.

## Reproducibility

- **Seeds.** The main study uses `SEED = 42` (Section 0) for Python, NumPy and PyTorch. The four frozen test drivers are drawn with it. The companion study screens with 42, confirms with 43 to 45, and scores the test drivers with 42 to 44. The notebooks do not force deterministic GPU kernels, so a rerun can differ slightly from the saved numbers.
- **Evaluation protocol.** The test drivers are never used for training, validation or tuning. The other 22 drivers form driver-grouped cross-validation folds. The test drivers are scored only after training, by the 12 final models (Section 8.5), the scaling models (Section 11), the classical baselines (Section 12), and two models in the companion study (its Section 16). The companion's confusion-loss model with pose is the same configuration as `F-I`, so those two scores are repeats.
- **Environment.** `uv.lock` pins every package version.

## Reused code

The project started from two Kaggle course notebooks by Emmanuel Pintelas on this competition, "Image-based ML Master - vision classification" (Lab 6, <https://www.kaggle.com/code/emmanuelpintelas/image-based-ml-master-vision-classification>) and "Lec 9 - ML Lab 7 - Transfer Learning with Residual Networks" (Lab 7, <https://www.kaggle.com/code/emmanuelpintelas/lec-9-ml-lab-7-transfer-learning-ml-master>). The original files are kept in the repository history ([Lab 6](https://github.com/raniahaas/CVCS5131-StateFarmDistractedDriver/blob/8aa10e0/kaggleDownloads/image-based-ml-master-vision-classification.ipynb), [Lab 7](https://github.com/raniahaas/CVCS5131-StateFarmDistractedDriver/blob/8aa10e0/kaggleDownloads/lec-9-ml-lab-7-transfer-learning-ml-mas-c2bf91.ipynb)).

- **Taken from them.** Data loading, class names and seeding. The idea of comparing a random split with a driver-grouped split (both notebooks warn about driver leakage). The ResNet-18 transfer-learning setup with dropout 0.30 and a linear head, trained with AdamW and weight decay 1e-4.
- **Changed.** The single `GroupShuffleSplit` became three-fold `GroupKFold` with four frozen test drivers drawn by seed. The training loop was rewritten with cached images, mixed precision, a OneCycle schedule and both initializations. The random-versus-grouped comparison became the leakage study.
- **Added.** Pose fusion, the driver adversaries, the identity probes, the scaling analysis, the classical baselines, Grad-CAM and the error analysis.
- **Removed.** The `SmallCNN` model, the per-class subsampling, and Lab 7's fixed list of test subjects.

Model architectures and pretrained weights come from `torchvision`. Published methods that the code implements are listed in the references of each notebook.

## Data use

The State Farm data is used under the Kaggle competition rules and is not redistributed. Neither `data/` nor the image caches are in this repository. The committed notebook outputs and figures show a few example frames for Figure 1 and the error analysis.

## AI usage

Generative AI tools (Claude, Gemini, and Cursor) were used for code development, debugging, figure formatting, and editing and polishing text. The authors verified all experimental designs, analyses, and reported results, and take full responsibility for their accuracy and integrity.

The scripts in `figures/` were generated with Claude. They are one-off helpers that build or update the paper's table and figures and analyze the saved results, and none of them trains a model.

- `make_ablation_table.py` writes Table 3 from the result CSVs.
- `make_result_figures.py` redraws the scaling and failure-case figures at print size.
- `make_error_decomposition.py` splits the final model's errors into image and pose evidence (Section 6).
- `make_model_assets.py` and `make_model_figure.py` compute and draw the architecture figure (Figure 1).
- `common.py` holds the inference helpers these scripts share with the main notebook.

The authors checked each script's output against the notebooks.
