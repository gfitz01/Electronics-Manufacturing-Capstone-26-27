# Electronics Manufacturing Capstone 2026-2027

This repository contains a practical casting-defect inspection system built on
top of the open-source [ManufacturingNet](https://github.com/ManufacturingNet/ManufacturingNet)
Python library.

The project trains and runs computer-vision models for manufacturing quality
inspection. Its current focus is the casting dataset:

1. **Stage one** classifies an image as good or defective.
2. **Stage two** identifies the defect types on defective parts: fray, chip,
   spot, and slash.
3. **Reporting tools** turn model runs and predictions into machine-readable
   JSON, CSV, and dashboard-ready inspection records.
4. **Live inspection** uses a saved stage-one model, and optionally a saved
   stage-two model, to classify camera or image-folder input.

## Acknowledgment

The original ManufacturingNet project was developed and maintained by the
Mechanical and AI Lab (MAIL) at Carnegie Mellon University. This repository
preserves the `ManufacturingNet` package and extends it for an electronics
manufacturing capstone project, including its AlexNet workflow, reporting
system, and casting-defect extensions.

ManufacturingNet documentation:

- [Project website](http://manufacturingnet.io/)
- [Original documentation](https://manufacturingnet.readthedocs.io/en/latest/)

The original MIT license remains applicable. See [LICENSE.txt](LICENSE.txt).

## What this fork adds

Compared with the original README/package description, this codebase includes:

- Local casting-image extraction and train/validation/small-split preparation.
- AlexNet training with augmentation, dev-set early stopping, and per-run
  report artifacts.
- Leakage and rotational-duplicate checks for trustworthy validation results.
- A hand-labelled, four-output stage-two defect classifier.
- Defect cutoffs, cross-validation, calibration, and threshold overrides.
- Machine-readable export of casting-level predictions for a frontend.
- A local HTTP API that serves `results/inspection.json`.
- Live webcam or image-folder inspection.
- Multi-part scanning and detector utilities.
- A repeatable setup check and unit tests.

## Requirements

- Windows, Linux, or macOS
- Python 3.9 through 3.12
- `pip` and `venv`
- Enough disk space for the image dataset and trained model weights
- PyTorch and torchvision
- A CUDA-enabled GPU is optional; training falls back to CPU

The required Python packages are listed in [requirements.txt](requirements.txt):

- PyTorch / torchvision
- NumPy and SciPy
- Matplotlib
- scikit-learn
- XGBoost
- timm
- tqdm
- Pillow
- Requests
- OpenCV
- pandas

Keep PyTorch and torchvision versions compatible. The requirements file targets
a matched pair rather than relying on separate independent installs.

## Setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python verify_setup.py
```

For Command Prompt or a terminal using POSIX-style activation:

```bat
.\.venv\Scripts\activate.bat
```

```bash
source .venv/bin/activate
```

The package is configured as `DeepManufacturing` for packaging, but Python
imports remain `ManufacturingNet`.

## Preparing the casting data

Download the casting dataset yourself or place an already extracted image
folder in a known location. The Google Drive download path is optional and may
be blocked by download quotas, so the local workflow is preferred.

```powershell
python prepare_data.py "C:\path\to\casting_data.zip"
```

or:

```powershell
python prepare_data.py "C:\path\to\casting_data"
```

The script creates:

```text
data/train/<class>/
data/val/<class>/
data_small/train/<class>/
data_small/val/<class>/
```

It also creates `data_small/` for a quick end-to-end test. Existing source
data is not modified or deleted.

If an archive or folder has a different layout, inspect the script's output;
it detects common train/validation layouts and flat class-folder layouts.

For primary dataset sources, use:

- Casting product image data from Kaggle
- CWRU Bearing Data Center
- Paderborn University KAt-DataCenter

Kaggle and dataset-download terms apply to data that is obtained externally.
The repository does not redistribute the downloaded image dataset.

## Stage-one training

The main inspection pipeline wrapper is [run.py](run.py).

```powershell
# Fast pipeline check
python run.py

# Full dataset
python run.py full

# Full dataset with training augmentation
python run.py full augment

# Leakage-reduced dataset
python run.py clean

# Custom directory containing train/, val/, and optionally dev/
python run.py --data data_grouped augment
```

The full dataset and augmented full dataset should use identical training
answers so that augmentation is the only intentional experimental difference.
AlexNet is interactive and asks for:

- Image size
- Pretrained weights
- Batch size
- Optimizer
- Learning rate
- Scheduler
- Epoch count
- Model-weight saving

A practical default for casting inspection is:

- Image size: `224 x 224 x 3`
- Pretrained model: `y`
- Batch size: `16`
- Optimizer: Adam
- Learning rate: `0.0001`
- Scheduler: StepLR, step `5`, factor `0.1`
- Epochs: `2` for the small set or `15` for a full run

If `train/`, `dev/`, and `val/` exist and a dev set is passed, training can
stop after a configured number of epochs without improvement on `dev/`. The
validation set is left as the held-out reporting set. This behavior is
available with:

```powershell
python run.py --data data_grouped augment
python run.py --data data_grouped augment --patience 8
python run.py --data data_grouped --dev C:\path\to\dev augment
```

## Training and reporting outputs

Each AlexNet run creates a timestamped directory such as:

```text
results/alexnet-aug-20260928-193733/
├── model_parameters.pth
├── results.json
├── summary.csv
├── predictions.csv
├── loss.png
└── accuracy.png
```

[examples/demo_report.py](examples/demo_report.py) demonstrates the report
format without training:

```powershell
python examples/demo_report.py
```

This writes synthetic data using the real reporting and metric code. Do not use
it as a model-performance result.

## Stage-two defect classification

Stage two is supervised by hand-labelled defect flags. It predicts four
independent outputs rather than choosing only one defect type.

```powershell
# Pilot learning curve
python train_defect_types.py

# Full training
python train_defect_types.py --full

# Alternative backbone
python train_defect_types.py --arch resnet18 --epochs 60
```

The stage-two workflow uses label files in `defect_types/`, rotation-duplicate
groups in `rotation_duplicates.csv`, and exports weights and thresholds under:

```text
defect_types/stage_two/
```

Before interpreting stage-two results, read the scripts' cross-validation and
group-awareness safeguards. A flat validation accuracy can hide poor
performance on rare defects such as chips.

## Exporting results for a dashboard

After stage-one and, if available, stage-two models exist:

```powershell
python export_results.py
python api.py
```

Open `http://127.0.0.1:8000/`.

The API reads `results/inspection.json` and serves:

- `GET /api/inspection-report`
- Static dashboard files from `../AI-Manufacturing-UI---Frontend`

Custom paths and port can be passed explicitly:

```powershell
python api.py --report results\inspection.json --frontend-dir C:\path\to\frontend --port 8000
```

The exported JSON uses the `casting-inspection/1` schema and contains both
summary metrics and one casting-level record per item.

## Live and batch inspection

Find available cameras:

```powershell
python live_inspect.py --list-cameras
```

Run live camera inspection:

```powershell
python live_inspect.py --camera 1
```

Step through an image folder as a camera feed:

```powershell
python live_inspect.py --images data_grouped\val
```

Live inspection automatically uses the newest trained AlexNet weights under
`results/` and the stage-two weights under `defect_types/stage_two/` when
present. For live-image setup and key controls, run the script with `-h`.

Additional inspection and data scripts include:

- `make_grouped_split.py` - leakage-aware data splits with a dev set
- `make_clean_split.py` - removes byte-identical leakage from training
- `check_leakage.py` and `check_rotations.py` - leakage and duplicate checks
- `apply_defect_types.py` - applies the stage-two pipeline
- `multi_inspect.py` - multiple-image or sheet inspection
- `train_detector.py` and `live_inspect.py` - multi-part detector workflow
- `compare_runs.py` - compare training runs

Use `python <script>.py --help` where supported for script-specific options.

## Using the ManufacturingNet library

The package still exposes the original AlexNet and reporting interfaces:

```python
from ManufacturingNet.models import AlexNet

AlexNet("data/train", "data/val", augment=True)
```

Prepare a local archive or flat image folder:

```python
from ManufacturingNet.datasets import use_local_archive, prepare_image_folder

use_local_archive("~/Downloads/casting_data.zip", destination="raw")
train_dir, val_dir = prepare_image_folder(
    "raw/casting_data",
    output="data",
    val_split=0.2,
)
```

The original broader library also contains dataset loaders, shallow-learning
models, signal preprocessing, additional CNN/LSTM/vision models, and tutorial
notebooks. These remain available for research and comparison, while the
casting scripts above are the maintained capstone workflow.

## Validation

Check the local environment:

```powershell
python verify_setup.py
```

Run the tests:

```powershell
python -m unittest discover -s tests -v
```

The tests cover report generation, the Google Drive download helper, and the
inspection-report API.

## Documentation and tutorials

- [QUICKSTART.md](QUICKSTART.md) - short setup and image-training guide
- [docs/](docs/) - Sphinx source documentation
- [tutorials/](tutorials/) - original and image-model notebooks
- [examples/](examples/) - synthetic reporting example

## License

This project retains the MIT license from the original source. See
[LICENSE.txt](LICENSE.txt).
