# Reproduce the local v3 export

Targets all Apple Silicon Macs (M1 and later) with macOS 15+. Conversion requires Python 3.11+, sufficient free space for the original checkpoint, a temporary extracted checkpoint and the exported models, and the pinned dependencies in `requirements.txt`. Keep this conversion environment separate from a NeMo reference environment.

Download `parakeet-tdt-0.6b-v3.nemo` from NVIDIA revision `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`. The exporter requires archive SHA-256 `3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d`; it does not resolve moving defaults or competitor assets.

```sh
python -m pip install -r Scripts/ParakeetV3/requirements.txt
python Scripts/ParakeetV3/export.py \
  --nemo /path/to/parakeet-tdt-0.6b-v3.nemo \
  --example-wav /path/to/real-mono-16khz-pcm16.wav \
  --precision fp32 --out /path/to/new-fp32-export
```

Use `--precision fp16` for the unquantized FP16 encoder/predictor/joint baseline. The frontend and all floating-point interfaces remain FP32. The example must be real speech lasting 0.5–15 seconds. Existing output directories are rejected. `--parts` can export individual components; only an all-component export receives a loadable SDK config.

The exporter reconstructs the source architecture from original weights, loads component state dictionaries strictly, retains full token/duration logits and writes package checksums, source attribution, an export record and a Torch example tensor reference. The example reference is not independent NeMo parity evidence. A new exporter revision must be validated against independent original-checkpoint captures, including numerical error envelopes, valid lengths/padding, teacher-forced state trajectories, full decode sequences and WER before deployment.

Load the completed local folder using `.experimentalParakeetV3`; see `Documentation/ExperimentalParakeetV3.md`. A single-function export has a fixed 15-second window; the shared-weight release export adds a 30-second function. The SDK handles longer offline recordings with bounded quiet-pause segmentation, overlapping token consensus and bounded blank-window recovery. It advertises neither CTC nor timing outputs and does not publish model files.

NVIDIA's original/derived weights retain CC BY 4.0 attribution. Exporter/runtime implementation is covered by this repository's license. The architecture code reuses BuilderHelm's own previously validated PyTorch encoder math with the v3 dimensions and bias/LSTM/vocabulary contracts.

M5 is the available Mac validation machine. Models are distributed as portable `.mlpackage` files and compiled locally; no M5-only compiled model or chip requirement is introduced. Other-chip performance is unmeasured hardware coverage, not a requirement to obtain M1 hardware.

For the shared-weight 15/30-second export, export a full FP16 15-second folder and a 30-second frontend/encoder folder, then merge them:

```sh
python Scripts/ParakeetV3/export.py --nemo /path/model.nemo --example-wav /path/real-speech.wav --precision fp16 --window-seconds 30 --parts frontend encoder --out /path/long-export
python Scripts/ParakeetV3/merge_windows.py --short /path/short-export --long /path/long-export --out /path/combined-export --split-encoder
python Scripts/ParakeetV3/stage_preprocessor.py /path/combined-export /path/bounded-frontend-export
```

The merger verifies source manifests, bisects each encoder into two approximately equal-weight programs, and uses Core ML constant deduplication across the corresponding 15/30-second functions. `Encoder` and `EncoderTail` run sequentially. Each encoder package is below 1 GB; the combined download remains approximately 1.27 GB. Omitting `--split-encoder` retains the single-encoder research layout. Splitting does not quantize or retrain the model. The utility’s random-data correctness check is disabled to avoid loading several large models together; numerical, token/frame, held-out accuracy and device checks are required before deployment. The short function remains the default; the runtime loads the 30-second encoder only for longer requests. Final model qualification and a public pinned descriptor are required before advertising a new export as released.

The frontend staging script adds `features`, `normalize_w15` and `normalize_w30` to the existing preprocessor, preserves all original functions and weight bytes, and sets `staged_preprocessor: true`. The runtime computes FP32 pre-emphasis, extracts at most 401 raw log-mel frames per call, then normalizes the assembled complete window. This bounds each DFT convolution while retaining the original normalization context. Validate the result against frozen full-window features, hosted CPU inference, the accuracy corpus and physical-device qualification before publishing a new revision. The script leaves the source export unchanged and requires a new destination outside it.

## Export Moondream Parakeet Ultra

Use the pinned [Ultra source](https://huggingface.co/moondream/parakeet-ultra/tree/73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b) and [BuilderHelm V3 bundle](https://huggingface.co/BuilderHelm/Parakeet-TDT-0.6B-V3-CoreML/tree/3578e62cd8d94e56337bcc23e8b21e7f25617fbf). From the V3 bundle, the exporter needs `config.json`, `vocab.json`, and `Preprocessor.mlpackage`. It checks the pinned hashes and verifies Ultra's tokenizer IDs against the V3 vocabulary.

```sh
python -m pip install -r Scripts/ParakeetV3/requirements.txt safetensors==0.8.0
python Scripts/ParakeetV3/export_ultra.py \
  --source /path/to/ultra-snapshot \
  --v3-bundle /path/to/v3-bundle \
  --out /path/to/ultra-exports
```

Both local variants use 15- and 30-second encoder windows, the FP32 V3 frontend, and Ultra's FP16 predictor and joint. The INT8 variant applies symmetric per-output-channel weight compression to both encoder stages. Both retain `precision: fp16` for the runtime and record the encoder storage format in `encoder_weight_format`. The upstream auxiliary VAD weights are recorded in the export receipt. Segmentation follows the V3 runtime's quiet-pause policy.

Load either variant with `try SpeechRecognizer(directory: modelURL, model: .experimentalParakeetV3)`. Each folder has its own checksum manifest and source receipt. Compare both against the original checkpoint and the shipping baseline before registering a downloadable model.
