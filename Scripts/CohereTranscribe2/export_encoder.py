"""Export one fixed window of the Cohere Transcribe 2.0 encoder and decoder-width projection."""

import argparse
import gc
import json
from pathlib import Path

import coremltools as ct
import numpy as np
import soundfile
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from conversion_precision import prepare_fp16_ffns, prepare_fp16_norms


WINDOW_FRAMES = 3500
MEL_BINS = 128


class EncoderExport(nn.Module):
    """Keep the upstream layers and expose the valid length as a tensor input."""

    def __init__(self, model):
        super().__init__()
        encoder = model.model.encoder
        self.subsampling = encoder.subsampler
        self.blocks = encoder.layers
        self.norm = encoder.out_norm
        self.project = model.model.multi_modal_projector
        frame_count = (WINDOW_FRAMES + 7) // 8
        self.register_buffer("mel_positions", torch.arange(WINDOW_FRAMES, dtype=torch.int32))
        self.register_buffer("encoder_positions", torch.arange(frame_count, dtype=torch.int32))
        cos, sin = encoder.rotary_emb(torch.empty(1, frame_count, 1), self.encoder_positions[None])
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def subsample(self, features, valid_length):
        features = features * (self.mel_positions < valid_length[:, None])[:, :, None]
        hidden = features.unsqueeze(1)
        for layer in self.subsampling.layers:
            hidden = layer(hidden)
            if isinstance(layer, nn.Conv2d):
                if layer.stride[0] == 2:
                    valid_length = (valid_length + 1) // 2
                positions = torch.arange(hidden.shape[2], dtype=torch.int32)
                hidden = hidden * (positions < valid_length[:, None])[:, None, :, None]
        hidden = hidden.transpose(1, 2).flatten(2)
        return self.subsampling.linear(hidden), valid_length

    def forward(self, input_features, feature_length):
        hidden, valid_length = self.subsample(input_features, feature_length)
        valid_frames = self.encoder_positions < valid_length[:, None]
        attention_mask = (~valid_frames)[:, None, None, :].to(hidden.dtype) * -10000
        for block in self.blocks:
            hidden = block(
                hidden,
                attention_mask=attention_mask,
                conv_mask=valid_frames[:, None, None, :],
                position_embeddings=(self.cos, self.sin),
            )
        return self.project(self.norm(hidden))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--seconds", type=int, default=35, help="Window length. Shorter windows are faster on short clips.")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 35:
        parser.error("--seconds must be between 1 and 35.")
    global WINDOW_FRAMES
    WINDOW_FRAMES = args.seconds * 100
    if args.output.exists() or args.output.suffix != ".mlpackage":
        parser.error("Output must be a new .mlpackage path.")

    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(args.snapshot, local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.snapshot, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    wrapper = EncoderExport(model).eval()

    fixtures = json.loads((args.snapshot / "tests/samples.json").read_text())["samples"]
    fixture = next(fixture for fixture in fixtures if fixture["language"] == "en")
    waveform, _ = soundfile.read(args.snapshot / "tests" / fixture["audio"], dtype="float32")
    with torch.inference_mode():
        torch.manual_seed(0)
        batch = processor.apply_transcription_request(waveform, language="en")
        # A fixture longer than a short window is cut to fit; both encoders see the same frames.
        features = batch["input_features"][:, :WINDOW_FRAMES]
        mask = batch["attention_mask"][:, :WINDOW_FRAMES]
        features = F.pad(features, (0, 0, 0, WINDOW_FRAMES - features.shape[1]))
        mask = F.pad(mask, (0, WINDOW_FRAMES - mask.shape[1]))
        length = mask.sum(-1).to(torch.int32)

        expected = model.model.encoder(features, attention_mask=mask)
        expected = model.model.multi_modal_projector(expected.last_hidden_state)
        valid = (int(length.item()) + 7) // 8
        if args.precision == "fp16":
            prepare_fp16_norms(wrapper)
            prepare_fp16_ffns(wrapper)
        actual = wrapper(features, length)
        torch.testing.assert_close(actual[:, :valid], expected[:, :valid], rtol=3e-4, atol=4e-4)
        print(f"PyTorch wrapper passed projected encoder parity on {valid} valid frames.", flush=True)
        expected_np = expected[:, :valid].numpy().copy()
        features_np = features.numpy().copy()
        length_np = length.numpy().copy()
        del expected, actual
        traced = torch.jit.trace(wrapper, (features, length), check_trace=False)

    # Free eager model weights before Core ML conversion to keep peak RAM bounded on 24 GB hosts.
    del model, wrapper, processor, batch, features, mask, length
    gc.collect()

    package = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_ONLY,
        compute_precision=ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32,
        inputs=[
            ct.TensorType(name="input_features", shape=(1, WINDOW_FRAMES, MEL_BINS), dtype=np.float32),
            ct.TensorType(name="feature_length", shape=(1,), dtype=np.int32),
        ],
        outputs=[ct.TensorType(name="encoder_hidden_states", dtype=np.float32)],
        skip_model_load=True,
    )
    del traced
    gc.collect()
    lock = json.loads(Path(__file__).with_name("source.lock.json").read_text())
    package.user_defined_metadata["checkpoint"] = f"{lock['repository']}@{lock['revision']}"
    package.user_defined_metadata["stage"] = f"{args.precision.upper()} projected encoder"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    package.save(str(args.output))
    parity_inputs = args.output.with_suffix(".parity.npz")
    np.savez(
        parity_inputs,
        input_features=features_np,
        feature_length=length_np,
        expected=expected_np,
    )
    print(f"Saved {args.output} and {parity_inputs}", flush=True)


if __name__ == "__main__":
    main()
