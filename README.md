# OmniGuard

**OmniGuard** is a capstone project exploring pose-based behavior monitoring and fall detection. It combines a spatial-temporal graph convolutional network (ST-GCN) with audio-energy and lighting signals to classify four behavior categories.

> **Project status:** Research prototype. Reported benchmark results are not clinical validation, and the Flask upload interface needs configuration before use.

## Overview

The visual pipeline extracts human pose landmarks, maps them to a 17-joint COCO skeleton, and classifies 60-frame sequences with a nine-block ST-GCN. The project also includes audio feature extraction and a rule-based audio override intended to help when visual fall cues are weak.

**Classes:** Normal activities of daily living (ADL), stimming, fall, and aggression.

## Features

- MediaPipe pose extraction and 17-joint COCO mapping
- Nine-block ST-GCN implemented in PyTorch
- Skeleton preprocessing with temporal interpolation and hip-centering
- RAM-cached dataset loading for training
- Brightness-weighted visual/audio fusion with an RMS-energy fall override
- Webcam/video inference script with temporally smoothed predictions
- Experimental Flask video-upload interface

## Architecture

1. Extract pose landmarks from video frames.
2. Map landmarks to the 17-joint COCO layout and form 60-frame sequences.
3. Normalize skeleton coordinates and classify the sequence with ST-GCN.
4. Where audio is available, use RMS energy and scene brightness in a rule-based fusion step.

MFCC features are extracted by the project, but a learned MFCC classifier is **not integrated into the default inference path**.

## Reported Results

The following results are reported by the project for its validation split and test clips; they should not be interpreted as clinical performance guarantees.

| Measure | Reported result |
|---|---:|
| Validation accuracy | 92.4% |
| Macro F1 | 92.0% |
| Training time | 182 min to 2.9 min for the reported 50-epoch comparison |
| Inference benchmark | ~52 FPS, under 20 ms reported latency |
| ST-GCN checkpoint | 3.1M parameters, 9.3 MB |

The reported inference benchmark used a Ryzen7 6800H and NVIDIA RTX 3070 Laptop GPU. A separate head-on fall video test showed the visual prediction change from 91.0% Normal ADL to a Fall prediction after the RMS-based audio override. This is an individual test clip, not a population-level result.

The validation set includes few fall examples, so accuracy and fall-detection results should be interpreted with that limitation in mind.

## Datasets

The project combines skeleton data from:

- ASDPose
- SSBD
- Le2i
- HBD21

Dataset archives may not be present in every clone. Obtain datasets from their official sources and follow each dataset's access and usage terms.

## Setup

Python 3.10 or later is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU support, install the PyTorch build that matches your CUDA environment using the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Train the Model

Place the expected dataset archives under `Dataset/skeletons/`, then run:

```powershell
python Model_Development\advanced_stgcn.py
```

The training script extracts and preprocesses the datasets and writes the best checkpoint to:

```text
Datasets_Usage/ProcessedSkeletonDataset/best_true_stgcn.pth
```

Training time depends on hardware, dataset availability, and configuration.

## Run Webcam or Video Inference

After training and generating the checkpoint:

```powershell
python Model_Development\inference.py --source 0
```

Use a video file instead of the webcam index:

```powershell
python Model_Development\inference.py --source "path\to\video.mp4"
```

Press `q` in the inference window to exit.

## Repository Layout

```text
.
├── Model_Development/
│   ├── advanced_stgcn.py
│   ├── inference.py
│   ├── process_user_video.py
│   └── Capstone_Model_Development.ipynb
├── Dataset/
├── Datasets_Usage/
├── paper_figures/
├── app.py
└── requirements.txt
```

## Limitations and Privacy

- This is a research prototype, not a medical device or clinically validated monitoring system.
- The reported validation results do not establish performance in real hospital or care environments.
- The current Flask upload path saves the uploaded video and buffers decoded frames. Do not use it with sensitive footage without first implementing and verifying appropriate retention and deletion controls.
- The Flask interface may require path and model-checkpoint configuration in a fresh clone.
- The ESP32/INMP441 concept is a proposed hardware blueprint, not a claimed deployed sensor system.

## License

No license is currently specified. Contact the project owner before reusing or redistributing this code.
