# Brain Tumor Detection using AI

A research application for classifying one de-identified, exported brain MRI slice into **Glioma, Meningioma, Pituitary, or No Tumor**. It includes MobileNetV2 training, a Flask API, a responsive dashboard and an optional Grad-CAM overlay.

The application loads `artifacts/brain_tumor_model.pth` by default. The companion `artifacts/brain_tumor_model.metrics.json` records the held-out accuracy, per-class metrics, confusion matrix, and training history for that checkpoint.

The local checkpoint scored 83.3% accuracy (1,315 of 1,579 images) and 82.5% macro F1. The run used 4,239 training images and 1,060 validation images after exact-duplicate filtering, with seed 42, batch size 24, two classifier epochs, and one fine-tuning epoch. The evaluation split is image-level because the dataset does not supply patient identifiers.

Use the results for research and engineering evaluation. A qualified radiologist should interpret the complete MRI study. A No Tumor output cannot rule out disease. The included workflow requires clinical validation on independent patient-level data before any clinical use. See the [National Cancer Institute’s overview of brain tumor diagnosis](https://www.cancer.gov/types/brain/patient/adult-brain-treatment-pdq).

## Directory structure

```text
brain-tumor-ai/
├── app.py                       # Flask routes, upload validation, inference
├── train.py                     # Training, callbacks, held-out evaluation, export
├── requirements.txt
├── README.md
├── model/
│   ├── __init__.py
│   ├── core.py                  # Image decoding, transforms, model/checkpoint contract
│   ├── data.py                  # Dataset loading, deduplication, split controls
│   └── gradcam.py               # Optional visualization
├── templates/
│   └── index.html               # HTML, CSS and JavaScript in one file
└── artifacts/                   # Created by training
    ├── brain_tumor_model.pth
    └── brain_tumor_model.metrics.json
```

## 1. Install

Use 64-bit Python 3.12. Run the following in the project directory.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

CPU execution is supported. For faster training on a compatible NVIDIA GPU, follow the [official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/) for a matched PyTorch 2.13 and Torchvision 0.28 CUDA build. The script detects CUDA automatically. Run with `--cpu` to force CPU training.

## 2. Prepare data

Download version 2 of the [Brain Tumor MRI Dataset by Masoud Nickparvar](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and extract it so that `--data-dir` points to the folder containing these two directories. This version provides 5,600 images in `Training/` and 1,600 in `Testing/` before duplicate filtering.

```text
data/brain-tumor-mri-dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── pituitary/
│   └── notumor/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── pituitary/
    └── notumor/
```

The script removes identical decoded images, keeps test copies in preference to train copies, and excludes exact images with conflicting labels. It reserves a validation fold from `Training/` and evaluates on processed `Testing/` only after model selection. For a source with verified patient identifiers, pass `--groups path/to/groups.csv` using one unique row per image. Use pseudonymous IDs consistently across both folders.

```csv
path,patient_id
Training/glioma/example.jpg,patient_0001
Testing/notumor/example.png,patient_0100
```

The group manifest keeps patients disjoint across training, validation, and test, removing training images when their patient is represented in the test partition. With image-folder data alone, independence across patients and near-duplicates cannot be verified. The dashboard labels the evaluation split accordingly. JPG and PNG exports are supported. Raw DICOM and MRI volumes require a separate pipeline.

## 3. Train or place the checkpoint

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe train.py --data-dir data/brain-tumor-mri-dataset
```

**macOS or Linux**

```bash
.venv/bin/python train.py --data-dir data/brain-tumor-mri-dataset
```

By default, the script downloads ImageNet weights on first use, trains the classification head for up to 12 epochs and fine-tunes the last four feature blocks for up to eight epochs. It pads and resizes to 224 × 224, applies ImageNet normalization, and uses mild affine and intensity augmentation during training. Early stopping and learning-rate reduction monitor validation loss. The lowest validation-loss checkpoint is selected. With limited memory, pass `--batch-size 8`. For offline training without cached ImageNet weights, use `--from-scratch` and explicitly configure epochs for that experiment.

The exported checkpoint contains its class order, input size, architecture, model weights and evaluation metadata. Per-epoch training and validation metrics plus held-out accuracy, cross-entropy loss, macro precision, macro recall, macro F1, per-class scores and the confusion matrix are written to the companion JSON file. The dashboard reads metrics from the loaded checkpoint. Train on your target data before using the application to interpret model behavior on that data.

To use an existing compatible checkpoint from this project, place it at `artifacts/brain_tumor_model.pth` or set `MODEL_PATH` to its path. Use only checkpoints you trust.

## 4. Launch and use

Run Waitress on loopback.

```powershell
.\.venv\Scripts\waitress-serve.exe --listen=127.0.0.1:8000 --threads=2 --max-request-body-size=8454144 --call app:create_app
```

```bash
.venv/bin/waitress-serve --listen=127.0.0.1:8000 --threads=2 --max-request-body-size=8454144 --call app:create_app
```

Open [the local dashboard](http://127.0.0.1:8000). Browse or drop a slice, verify the preview, optionally select Grad-CAM, then click **Analyze Scan**. If the model is missing, the dashboard explains how to enable analysis. Restart the application after placing or replacing the checkpoint.

In this workspace, the Python environment is in `work/venv` and the dashboard uses port 8765. To relaunch it from `outputs/brain-tumor-ai`, run the following in PowerShell.

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
..\..\work\venv\Scripts\python.exe -m waitress --listen=127.0.0.1:8765 --threads=2 --max-request-body-size=8454144 --call app:create_app
```

For API use, send `multipart/form-data` with the `image` field and optional `gradcam=1`. On Windows use `curl.exe` if `curl` is a PowerShell alias.

```bash
curl -F "image=@sample.png" -F "gradcam=1" http://127.0.0.1:8000/predict
curl http://127.0.0.1:8000/health
```

A successful response contains `predicted_class`, `class_id`, `confidence_pct`, four entries in `probabilities`, `interpretation`, `gradcam_requested` and `gradcam_data_url`. The last field is a PNG data URL when a positive overlay is available, otherwise it is null. The four independently rounded softmax scores can sum to slightly above or below 100%. They are uncalibrated model scores and do not estimate an individual’s risk. Grad-CAM shows regions that increased the selected class score and cannot establish a tumor’s location or extent.

| Status | Meaning |
| --- | --- |
| 400 | Missing or repeated image field, or invalid Grad-CAM flag |
| 413 | Upload too large |
| 415 | Unsupported, damaged, animated, or out-of-bounds image |
| 429 | Inference slot busy. Retry after the response’s `Retry-After` interval |
| 503 | Checkpoint unavailable |

## Operational scope

The app caps uploads at 8 MiB per image, accepts one JPEG or PNG frame with dimensions from 32 to 4,096 pixels per side and at most 16 megapixels, and processes one inference at a time per worker process. The app does not retain uploads for analysis. Multipart parsing can spool larger requests to the operating system’s temporary storage. Use de-identified images and avoid logging upload data or prediction responses.

The supplied setup binds to localhost. For an authorized network deployment, require authentication and access controls at the reverse proxy, terminate TLS there, and configure request limits, rate limits, monitoring and temporary storage appropriate for the data handled. See the [Waitress server settings](https://docs.pylonsproject.org/projects/waitress/en/stable/arguments.html).

## Interface photography

The dashboard uses the supplied screen recording as its layout reference. The built-in ImageGen tool created the two decorative photographs. The gallery uses resized samples from the linked Brain Tumor MRI Dataset under CC BY 4.0.

`static/mri-hero.webp`

> Create a wide 16:9 photorealistic editorial photograph for the full-bleed hero of an MRI research website. A candid radiology workstation in a quiet contemporary hospital imaging suite, viewed close across the workbench, with recognizable grayscale brain MRI slices on a monitor to the left and the white sleeve and blue-gloved hand of an imaging researcher reaching in on the right. Warm beige and charcoal surfaces, muted blue, natural subdued light and tactile documentary detail. Keep the middle visually calm and dark enough for a white headline over the photograph. No text, logos, watermarks, patient identifiers, or graphics.

`static/mri-research.webp`

> Create a wide 16:9 photorealistic editorial photograph for a full-bleed section of an MRI research website. At a bright modern imaging suite, a radiology researcher in navy scrubs stands beside an empty white MRI scanner and adjusts the head coil on its patient table. Natural light, warm-neutral walls, authentic clinical setting, candid documentary feel, side view with the researcher near center-left and the scanner bore clearly visible on the right. No text, logos, watermarks, or patients.
