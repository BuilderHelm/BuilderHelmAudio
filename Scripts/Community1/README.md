# pyannote Community-1 Core ML Conversion

Converts the pinned upstream [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1/tree/3533c8cf8e369892e6b79ff1bf80f7b0286a54ee) checkpoint (CC-BY-4.0) into the 4 Core ML bundles + PLDA JSON parameters used by `OfflineDiarizer` (`Segmentation.mlmodelc`, `FBank.mlmodelc`, `Embedding.mlmodelc`, `PldaRho.mlmodelc`, `plda-parameters.json`).

## Usage

```bash
python3.11 -m venv .venv-community1
.venv-community1/bin/pip install -r Scripts/Community1/requirements.txt
.venv-community1/bin/python Scripts/Community1/build_community1.py \
  --model-root ./community1-src \
  --work-dir ./build/community1-work \
  --release-dir ./build/speaker-diarization-community-1-coreml
```

Adapted from `FluidInference/mobius` (Apache-2.0).
