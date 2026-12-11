# Nemotron 3 Diarization Core ML Conversion

Reproducible BuilderHelmAudio conversion pipeline for [`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization) (`offline` preset, 8 speakers, 10 ms output resolution).

## Upstream Source

- **Repository:** `nvidia/Nemotron-3-Diarization`
- **Pinned revision:** `52a432672732425e4c19765b9fec9b5810e6f4ba`
- **Files:** `config.json` (`dd795ec0…`), `model.safetensors` (`c074d863…`)
- **License:** OpenMDW-1.1

## Usage

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r Scripts/Nemotron3/requirements.txt

DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer \
  .venv/bin/python Scripts/Nemotron3/convert_nemotron3.py \
  --src-dir /path/to/nemotron3-src \
  --work-dir /tmp/nemotron3-work \
  --release-dir /tmp/nemotron-3-diarization-coreml
```

## Output Layout

- `monolithic/v2/Nemotron3Diarizer_offline.mlmodelc` (FP16 31-layer RoPE Transformer + 10 ms subpixel upsampling head)
- `learnable_sil_emb.bin` (512-dim Float32 silence embedding, 2,048 bytes)
- `mlpackages/Nemotron3Diarizer_offline.mlpackage`, `provenance.json`, `README.md`, `NOTICE.md`
