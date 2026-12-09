"""Export one Cohere Transcribe 2.0 decoder step with a fixed, host-managed self-attention cache."""

import argparse
import gc
import json
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSpeechSeq2Seq
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from decoder_contract import CACHE_SHAPE, CACHE_SLOTS, ENCODER_FRAMES, HEAD_SIZE, HIDDEN_SIZE, LAYERS, OUTPUTS, step_inputs
from conversion_precision import prepare_fp16_norms


class DecoderStep(nn.Module):
    """Return logits and the current position's K/V so the caller can advance the cache."""

    def __init__(self, model):
        super().__init__()
        decoder = model.model.decoder
        self.embedding = decoder.embed_tokens
        self.layers = decoder.layers
        self.norm = decoder.norm
        self.output = model.proj_out
        self.register_buffer("cache_positions", torch.arange(CACHE_SLOTS, dtype=torch.int32))
        self.register_buffer("encoder_positions", torch.arange(ENCODER_FRAMES, dtype=torch.int32))
        cos, sin = decoder.rotary_emb(torch.empty(1, CACHE_SLOTS, 1), self.cache_positions[None])
        self.register_buffer("cos", cos[0])
        self.register_buffer("sin", sin[0])

    def self_attention(self, layer, hidden, cos, sin, write_slot, prefix_mask, old_key, old_value):
        attention = layer.self_attn
        query = attention.q_norm(attention.q_proj(hidden).reshape(1, 1, -1, HEAD_SIZE)).transpose(1, 2)
        key = attention.k_norm(attention.k_proj(hidden).reshape(1, 1, -1, HEAD_SIZE)).transpose(1, 2)
        value = attention.v_proj(hidden).reshape(1, 1, -1, HEAD_SIZE).transpose(1, 2)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        attended, _ = eager_attention_forward(
            attention,
            query,
            torch.where(write_slot, key, old_key),
            torch.where(write_slot, value, old_value),
            prefix_mask,
            scaling=attention.scaling,
        )
        return attention.o_proj(attended.reshape(1, 1, HIDDEN_SIZE)), key, value

    def forward(self, token_id, position_id, encoder_hidden_states, encoder_length, key_cache, value_cache):
        hidden = self.embedding(token_id)
        cos = torch.index_select(self.cos, 0, position_id).unsqueeze(0)
        sin = torch.index_select(self.sin, 0, position_id).unsqueeze(0)
        write_slot = (self.cache_positions == position_id).reshape(1, 1, CACHE_SLOTS, 1)
        prefix_mask = (self.cache_positions > position_id).reshape(1, 1, 1, CACHE_SLOTS).to(hidden.dtype) * -10000
        audio_mask = (self.encoder_positions >= encoder_length).reshape(1, 1, 1, ENCODER_FRAMES)
        audio_mask = audio_mask.to(hidden.dtype) * -10000
        keys = []
        values = []
        for index, layer in enumerate(self.layers):
            attended, key, value = self.self_attention(
                layer, layer.input_layernorm(hidden), cos, sin, write_slot, prefix_mask,
                key_cache[index], value_cache[index],
            )
            hidden = hidden + attended
            attended, _ = layer.encoder_attn(
                layer.post_attention_layernorm(hidden), encoder_hidden_states, attention_mask=audio_mask,
            )
            hidden = hidden + attended
            hidden = hidden + layer.mlp(layer.final_layernorm(hidden))
            keys.append(key)
            values.append(value)
        return self.output(self.norm(hidden)), torch.stack(keys), torch.stack(values)


def capture_parity(model, encoder_fixture, reference_record):
    with np.load(encoder_fixture, allow_pickle=False) as fixture:
        source = fixture["expected"]
    valid = source.shape[1]
    states = np.pad(source, ((0, 0), (0, ENCODER_FRAMES - valid), (0, 0)))
    encoder_states = torch.from_numpy(states)
    encoder_mask = torch.arange(ENCODER_FRAMES)[None] < valid
    keys = np.zeros(CACHE_SHAPE, dtype=np.float32)
    values = np.zeros_like(keys)
    tokens = reference_record["token_ids"]
    last_prompt_position = len(reference_record["prompt_ids"]) - 1
    positions = {0, last_prompt_position, last_prompt_position + 3, len(tokens) - 2}
    checkpoints = []
    cache = None

    with torch.inference_mode():
        for position, token in enumerate(tokens[:-1]):
            ref = model.model.decoder(
                input_ids=torch.tensor([[token]]),
                encoder_hidden_states=encoder_states,
                encoder_attention_mask=encoder_mask,
                use_cache=True,
                cache=cache,
            )
            cache = ref.cache
            source_layers = cache.self_attention_cache.layers
            expected_keys = torch.stack([layer.keys[:, :, -1:, :] for layer in source_layers])
            expected_values = torch.stack([layer.values[:, :, -1:, :] for layer in source_layers])

            if position in positions:
                arrays = step_inputs(token, position, states, valid, keys, values)
                expected = (model.proj_out(ref.last_hidden_state), expected_keys, expected_values)
                if position >= last_prompt_position and int(expected[0].argmax()) != tokens[position + 1]:
                    raise ValueError(f"Upstream decoder and reference sequence disagree at position {position}")
                checkpoints.append({
                    **{key: array.copy() for key, array in arrays.items()},
                    **{key: tensor.numpy() for key, tensor in zip(OUTPUTS, expected)},
                })
            keys[:, :, :, position:position + 1, :] = expected_keys.numpy()
            values[:, :, :, position:position + 1, :] = expected_values.numpy()
    return checkpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("encoder_fixture", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".mlpackage":
        parser.error("Output must be a new .mlpackage path.")

    torch.set_num_threads(4)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.snapshot, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    ).eval()
    if len(model.model.decoder.layers) != LAYERS or model.generation_config.max_length != CACHE_SLOTS:
        raise ValueError("The checkpoint does not match the Cohere 2.0 decoder contract.")
    wrapper = DecoderStep(model).eval()

    fixtures = json.loads((args.snapshot / "tests/samples.json").read_text())["samples"]
    encoder_sample = next(fixture for fixture in fixtures if fixture["language"] == "en")
    reference = json.loads(args.reference.read_text())
    row = next(record for record in reference["records"]
               if record["sample_id"] == encoder_sample["sample_id"] and record["transcript_mode"] == "verbatim")
    checkpoints = capture_parity(model, args.encoder_fixture, row)
    if args.precision == "fp16":
        prepare_fp16_norms(wrapper)
    sample = {key: value for key, value in checkpoints[0].items() if key not in OUTPUTS}
    with torch.inference_mode():
        for checkpoint in checkpoints:
            inputs = tuple(torch.from_numpy(checkpoint[key]) for key in sample)
            results = wrapper(*inputs)
            for key, result in zip(OUTPUTS, results):
                torch.testing.assert_close(result, torch.from_numpy(checkpoint[key]), rtol=3e-4, atol=4e-4, msg=key)
        traced = torch.jit.trace(wrapper, tuple(torch.from_numpy(value) for value in sample.values()), check_trace=False)
    print(f"PyTorch decoder wrapper passed logits and cache parity at {len(checkpoints)} positions.", flush=True)

    # Free full model (including 48-layer encoder) before Core ML conversion.
    del model, wrapper
    gc.collect()

    package = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_units=ct.ComputeUnit.CPU_ONLY,
        compute_precision=ct.precision.FLOAT16 if args.precision == "fp16" else ct.precision.FLOAT32,
        inputs=[ct.TensorType(name=key, shape=value.shape, dtype=value.dtype.type)
                for key, value in sample.items()],
        outputs=[ct.TensorType(name=key, dtype=np.float32) for key in OUTPUTS],
        skip_model_load=True,
    )
    del traced
    gc.collect()
    package.user_defined_metadata["checkpoint"] = reference["checkpoint"]
    package.user_defined_metadata["stage"] = f"{args.precision.upper()} one-token decoder"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    package.save(str(args.output))
    parity_path = args.output.with_suffix(".parity.npz")
    np.savez_compressed(
        parity_path, **{key: np.stack([record[key] for record in checkpoints]) for key in checkpoints[0]}
    )
    print(f"Saved {args.output} and {parity_path}", flush=True)


if __name__ == "__main__":
    main()
