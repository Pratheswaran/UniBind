# Architecture Notes

## 1. Official UniBind baseline

UniBind addresses modality imbalance by using LLM-generated textual descriptions to construct semantic embedding centers that are not tied to one privileged modality.

### Core components

1. **Modality-specific preprocessing** prepares image, audio, video, point-cloud, thermal, and event inputs.
2. **Shared multimodal backbone** maps heterogeneous inputs into a common embedding space.
3. **LLM-generated descriptions** provide semantically richer class information.
4. **Center embedding bank** represents classes through description-derived semantic centers.
5. **Zero-shot branch** classifies normalized inputs by similarity to the center bank.
6. **Fine-tuning branch** learns modality-specific projection layers using paired data and contrastive optimization.

### Upstream image inference

For the official image demo:

1. Load `ckpts/pretrained_weights.pt`.
2. Load `centre_embs/image_in_center_embeddings.pkl`.
3. Transform `assets/image_chair.jpg` and `assets/image_dog.jpg`.
4. Encode the images with the UniBind backbone.
5. L2-normalize the visual and center embeddings.
6. Compute the embedding-similarity matrix.
7. Apply softmax and select the top class center.

## 2. Confidence-aware extension

The published follow-on study separates representation quality from inference reliability. Strong shared embeddings do not guarantee that a prediction's confidence reflects its likelihood of being correct.

### Added components

1. **Base prediction** produces logits from the modality representation.
2. **Temperature scaling** calibrates the softmax distribution using a held-out validation set.
3. **Predictive entropy** measures distributional uncertainty.
4. **Reliability gate** compares calibrated confidence and entropy with decision thresholds.
5. **Cross-modal fallback** uses CLIP zero-shot classification, VQA-style verification, and BLIP captioning when evidence is weak.
6. **Decision integration** returns the predicted label, calibrated confidence, uncertainty, and fallback-validated outcome.

### Evaluation described in the paper

- Image modality: CIFAR-100 with a ResNet backbone
- Video modality: action recognition with R3D-18
- Calibration: temperature scaling
- Reliability evaluation: ECE, reliability diagrams, confidence-accuracy alignment, entropy, and qualitative fallback analysis
- Reported ECE: `0.1054` before calibration and `0.0438` after calibration

## 3. Boundary between the projects

The official UniBind project is a representation-learning method authored by Lyu et al. The confidence-aware framework is a separate research extension by Abbas, Hariharan, Sankar, Selvaraj, and Jiao. This repository documents how the two ideas relate without implying that the extension is part of the upstream authors' codebase.

## 4. Current public-release boundary

This repository currently publishes:

- reproducible environment documentation;
- dependency and asset validation code;
- architecture and attribution notes; and
- links to the official implementation and peer-reviewed paper.

It does not currently publish:

- the upstream authors' source-code mirror;
- pretrained model weights or center embeddings;
- restricted or large datasets; or
- the complete experimental implementation of the confidence-aware extension.

