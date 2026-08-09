# UniBind Reproduction & Confidence-Aware Extension

An independent reproduction workspace for **UniBind: LLM-Augmented Unified and Balanced Representation Space to Bind Them All** (CVPR 2024), together with documentation of a subsequent confidence-aware multimodal research extension.

> [!IMPORTANT]
> The original UniBind architecture and implementation were created by Lyu et al. The authoritative source code is maintained at [QC-LY/UniBind](https://github.com/QC-LY/UniBind) under the MIT License. This repository documents my reproduction environment, validation workflow, and research extension; it does not present the upstream implementation as my own.

[Portfolio](https://pratheswaran.com) · [IEEE publication](https://doi.org/10.1109/SIEDS69358.2026.11540272) · [Original UniBind repository](https://github.com/QC-LY/UniBind) · [Original UniBind paper](https://arxiv.org/abs/2403.12532)

## Project scope

This repository has two clearly separated goals:

1. **Upstream reproduction** - provide a repeatable Windows/Conda workflow for running the official UniBind image demo locally with an NVIDIA GPU.
2. **Reliability extension** - document the research direction developed in *From Weak Embeddings to Trustworthy Multimodality: Modality-Agnostic Learning with Confidence-Aware Fallback*.

UniBind creates modality-agnostic embedding centers from LLM-generated descriptions and aligns heterogeneous modalities in a shared semantic space. The upstream implementation supports image, audio, video, point-cloud, thermal, and event inputs in zero-shot and fine-tuned settings.

## Reproduction status

| Component | Status | Notes |
|---|---|---|
| Local environment | Validated | Windows, Conda `unibind`, Python 3.10.19, PyTorch CUDA build, RTX 4060 detected |
| Dependency and asset checks | Available | Run `scripts/verify_environment.py` |
| Image-demo procedure | Documented | Uses the official weights, image center embeddings, and sample assets |
| Six-modality evaluation | Upstream-dependent | Requires the official code, modality packages, datasets, weights, and center embeddings |
| Confidence-aware extension | Research documented | Published methodology and results; full research implementation is not yet released here |

## Upstream UniBind pipeline

```mermaid
flowchart LR
    A[Input modality] --> B[Modality encoder]
    B --> C[Normalized embedding]
    D[LLM descriptions] --> E[Semantic center bank]
    C --> F[Similarity matching]
    E --> F
    F --> G[Zero-shot prediction]
    C --> H[Trainable projection]
    H --> I[Fine-tuned prediction]
```

The official quick-start pipeline compares normalized modality embeddings with pretrained semantic center embeddings and selects the nearest class center.

## Confidence-aware research extension

The follow-on framework adds reliability assessment after multimodal representation learning:

```mermaid
flowchart LR
    A[Base logits] --> B[Temperature scaling]
    B --> C[Calibrated probabilities]
    C --> D[Entropy and confidence]
    D --> E{Reliable?}
    E -->|Yes| F[Accept]
    E -->|No| G[CLIP, VQA, BLIP fallback]
    G --> H[Cross-modal validation]
    F --> I[Final output]
    H --> I
```

The study evaluated image and video modalities using CIFAR-100 and an action-recognition dataset. Temperature scaling reduced Expected Calibration Error from **0.1054 to 0.0438**. Low-confidence cases triggered cross-modal validation using CLIP, VQA-style reasoning, and BLIP captioning.

Read the peer-reviewed paper: [IEEE Xplore](https://ieeexplore.ieee.org/document/11540272) · [DOI](https://doi.org/10.1109/SIEDS69358.2026.11540272)

## Quick start

### 1. Create the local environment

```powershell
conda env create -f environment.yml
conda activate unibind
```

Install a PyTorch build compatible with your NVIDIA driver and CUDA runtime by following the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

### 2. Clone the authoritative implementation

```powershell
git clone https://github.com/QC-LY/UniBind.git external/UniBind
```

The `external/` directory is intentionally ignored so upstream code is not duplicated or presented as original work.

### 3. Add the required model assets

Place the official downloads inside the upstream clone:

```text
external/UniBind/
├── ckpts/
│   └── pretrained_weights.pt
├── centre_embs/
│   └── image_in_center_embeddings.pkl
└── assets/
    ├── image_chair.jpg
    └── image_dog.jpg
```

Download links are maintained in the [official UniBind README](https://github.com/QC-LY/UniBind#quick-start).

### 4. Validate the setup

```powershell
python scripts/verify_environment.py --project-root external/UniBind --modality image
```

### 5. Run the official image demo

```powershell
cd external/UniBind
python demo_for_image.py
```

Expected upstream sample output:

```text
The categories are: ['folding chair', 'Shetland sheepdog, Shetland sheep dog, Shetland']
```

See [docs/SETUP_WINDOWS.md](docs/SETUP_WINDOWS.md) for the complete procedure and troubleshooting notes.

## Repository contents

```text
.
├── README.md
├── environment.yml
├── scripts/
│   └── verify_environment.py
├── docs/
│   ├── ARCHITECTURE.md
│   └── SETUP_WINDOWS.md
├── CITATIONS.md
├── LICENSE
└── .gitignore
```

## Research team

The confidence-aware extension was developed by Ajmal Abbas, Pratheswaran Hariharan, Aswin Sankar, Vishnu Selvaraj, and Long Jiao at the University of Massachusetts Dartmouth.

## Responsible use and limitations

- The upstream model depends on large external weights and center-embedding files that are not stored in this repository.
- Full six-modality execution may require Linux/WSL and compiled CUDA extensions.
- The fallback threshold in the published study is fixed and may not generalize across datasets or distribution shifts.
- Temperature scaling uses a global parameter and should be refit on an independent validation set for each deployment context.

## Attribution

Please cite both the original UniBind work and the reliability-extension paper when building on both components. Ready-to-copy references are provided in [CITATIONS.md](CITATIONS.md).

