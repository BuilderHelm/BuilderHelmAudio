# Silero VAD v6.2.1 Core ML Conversion

Converts the pinned upstream [`snakers4/silero-vad`](https://github.com/snakers4/silero-vad/tree/7e30209a3e901f9842f81b225f3e93d8199902b1) v6.2.1 PyTorch JIT checkpoint (`silero_vad.jit`, MIT license) into a unified 256 ms Core ML MLProgram (`silero-vad-unified-256ms-v6.2.1.mlmodelc`).

## Usage

```bash
python3.11 -m venv .venv-silero
.venv-silero/bin/pip install -r Scripts/SileroVAD/requirements.txt
.venv-silero/bin/python Scripts/SileroVAD/convert_silero_vad.py \
  --output-dir ./build/silero-vad-v6.2.1 \
  --speech-wav Tests/BuilderHelmAudioTests/Fixtures/speech.wav
```

Outputs:
- `silero-vad-unified-256ms-v6.2.1.mlpackage`
- `silero-vad-unified-256ms-v6.2.1.mlmodelc`
- `provenance.json` (upstream SHA-256, tool versions, PyTorch-vs-CoreML parity metrics, and compiled file hashes)
