# Parakeet Realtime EOU 120M Core ML Conversion

Reproducible BuilderHelmAudio conversion pipeline for [`nvidia/parakeet_realtime_eou_120m-v1`](https://huggingface.co/nvidia/parakeet_realtime_eou_120m-v1) (`160ms` live-caption profile).

## Upstream Source

- **Repository:** `nvidia/parakeet_realtime_eou_120m-v1`
- **Pinned revision:** `a7e2b4629593dce0ec19f600e00e9904353fda2d`
- **Checkpoint:** `parakeet_realtime_eou_120m-v1.nemo` (SHA-256 `6603a22a53b7c1a4bac4736cb24628fb568a7102ba931a28c799e2e72f109893`)
- **License:** NVIDIA Open Model License

## Usage

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r Scripts/ParakeetEOU/requirements.txt

DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  .venv/bin/python Scripts/ParakeetEOU/convert_parakeet_eou.py \
  --nemo-path /path/to/parakeet_realtime_eou_120m-v1.nemo \
  --work-dir /tmp/eou120m-work \
  --release-dir /tmp/parakeet-realtime-eou-120m-coreml
```

## Output Layout

- `160ms/streaming_encoder.mlmodelc` (FP16, 17-frame mel chunk + 16-frame mel pre-cache, 2 valid output frames)
- `160ms/decoder.mlmodelc` (FP16, 1-layer 640-dim LSTM prediction network)
- `160ms/joint_decision.mlmodelc` (FP16, single-step joint network + top-64 logits)
- `160ms/vocab.json` (1,026 SentencePiece tokens)
- `mlpackages/160ms/`, `provenance.json`, `README.md`, `NOTICE.md`
