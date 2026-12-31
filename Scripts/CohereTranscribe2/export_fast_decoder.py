"""Export the stateful Cohere Transcribe 2.0 decoder that BuilderHelmAudio's `CohereFastDecoder` runs.

Cross-attention keys and values are computed once per clip, and the self-attention cache lives in Core ML
state, so each token is one small Neural Engine call. `prefill` runs the six-token prompt and `step` runs
one token. Shorter windows get their own pair, such as `prefill10` and `step10`; all of them share one copy
of the weights, stored as 6-bit lookup tables.
"""

import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as opt
import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

HIDDEN, HEADS, KV_HEADS, HEAD_SIZE = 1024, 8, 4, 128
PROMPT = 6
# Window seconds: self-attention slots. Each holds the prompt, 16 tokens per second and 48 spare.
SLOTS = {10: 224, 20: 384, 35: 512}
PREFIX = "transf_decoder._decoder."


class Norm(nn.Module):
    """FP16-safe RMS norm, the same formula as `conversion_precision.py`."""

    def __init__(self, weight, eps=2.44140625e-10):
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.root = math.sqrt(eps) * 1000

    def forward(self, x):
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=0.001)
        normal, floor = x / scale, (self.root / scale) * 0.001
        return (normal * torch.rsqrt(normal.square().mean(dim=-1, keepdim=True) + floor.square())) * self.weight


def linear(weight):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    layer.weight = nn.Parameter(weight)
    return layer


def rotate(x, cos, sin):
    a, b = x[..., : HEAD_SIZE // 2], x[..., HEAD_SIZE // 2 :]
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, get, name):
        super().__init__()
        self.q, self.k, self.v, self.o = (linear(get(f"{name}.{part}_proj")) for part in "qkvo")
        self.q_norm, self.k_norm = Norm(get(f"{name}.q_norm")), Norm(get(f"{name}.k_norm"))


class Layer(nn.Module):
    def __init__(self, weights, index):
        super().__init__()

        def get(name):
            return weights[f"{PREFIX}layers.{index}.{name}.weight"]

        self.self_attention, self.cross_attention = Attention(get, "self_attention"), Attention(get, "cross_attention")
        self.self_norm, self.cross_norm, self.ffn_norm = (Norm(get(name)) for name in ("self_norm", "cross_norm", "ffn_norm"))
        self.gate, self.up, self.down = (linear(get(f"ffn.{part}_proj")) for part in ("gate", "up", "down"))


class FastDecoder(nn.Module):
    def __init__(self, weights, layers, seconds, mode):
        super().__init__()
        self.mode, self.slot_count, self.frame_count = mode, SLOTS[seconds], (seconds * 100 + 7) // 8
        embedding = weights[f"{PREFIX}embedding.token_embedding.weight"]
        self.emb = nn.Embedding(*embedding.shape)
        self.emb.weight = nn.Parameter(embedding)
        self.layers = nn.ModuleList(Layer(weights, index) for index in range(layers))
        self.norm = Norm(weights[f"{PREFIX}final_norm.weight"])
        inverse = 1 / (10000.0 ** (torch.arange(0, HEAD_SIZE, 2).float() / HEAD_SIZE))
        angles = torch.arange(self.slot_count).float()[:, None] * inverse
        angles = torch.cat((angles, angles), -1)
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())
        self.register_buffer("slots", torch.arange(self.slot_count, dtype=torch.int32))
        self.register_buffer("frames", torch.arange(self.frame_count, dtype=torch.int32))
        for name, shape in self.state_shapes(layers).items():
            self.register_buffer(name, torch.zeros(shape))

    def state_shapes(self, layers):
        own, cross = (1, KV_HEADS, self.slot_count, HEAD_SIZE), (1, HEADS, self.frame_count, HEAD_SIZE)
        return {f"{kind}_{index}": own if kind.startswith("self") else cross
                for index in range(layers) for kind in ("self_key", "self_value", "cross_key", "cross_value")}

    def blocks(self, hidden, cos, sin, position, count, mask, audio, cross):
        # Fixed-shape cache write: a one-hot slot mask instead of a slice that depends on the position.
        if cross is None:
            here = (self.slots == position).reshape(1, 1, self.slot_count, 1)
        for index, layer in enumerate(self.layers):
            attention, x = layer.self_attention, layer.self_norm(hidden)
            query = rotate(attention.q_norm(attention.q(x).reshape(1, count, HEADS, HEAD_SIZE)).transpose(1, 2), cos, sin)
            key = rotate(attention.k_norm(attention.k(x).reshape(1, count, KV_HEADS, HEAD_SIZE)).transpose(1, 2), cos, sin)
            value = attention.v(x).reshape(1, count, KV_HEADS, HEAD_SIZE).transpose(1, 2)
            keys, values = getattr(self, f"self_key_{index}"), getattr(self, f"self_value_{index}")
            if cross is None:
                new_keys, new_values = torch.where(here, key, keys), torch.where(here, value, values)
            else:
                empty = torch.zeros(1, KV_HEADS, self.slot_count - count, HEAD_SIZE)
                new_keys, new_values = (torch.cat((part, empty), 2) for part in (key, value))
            keys[:] = new_keys
            values[:] = new_values
            # Grouped-query attention without repeating keys and values: 4 groups x (2 heads * count) queries.
            query = query.reshape(1, KV_HEADS, 2 * count, HEAD_SIZE)
            scores = torch.softmax(query @ new_keys.transpose(2, 3) * HEAD_SIZE**-0.5 + mask, -1) @ new_values
            hidden = hidden + attention.o(scores.reshape(1, HEADS, count, HEAD_SIZE).transpose(1, 2).reshape(1, count, HIDDEN))

            attention = layer.cross_attention
            query = attention.q_norm(attention.q(layer.cross_norm(hidden)).reshape(1, count, HEADS, HEAD_SIZE)).transpose(1, 2)
            keys, values = cross[index] if cross else (getattr(self, f"cross_key_{index}"), getattr(self, f"cross_value_{index}"))
            scores = torch.softmax(query @ keys.transpose(2, 3) * HEAD_SIZE**-0.5 + audio, -1) @ values
            hidden = hidden + attention.o(scores.transpose(1, 2).reshape(1, count, HIDDEN))
            x = layer.ffn_norm(hidden)
            hidden = hidden + layer.down(F.silu(layer.gate(x)) * layer.up(x))
        return hidden

    def audio_mask(self, length, dtype):
        return (self.frames >= length).reshape(1, 1, 1, self.frame_count).to(dtype) * -10000

    def prefill(self, token_ids, encoder_hidden_states, encoder_length):
        cross = []
        for index, layer in enumerate(self.layers):
            attention, shape = layer.cross_attention, (1, self.frame_count, HEADS, HEAD_SIZE)
            key = attention.k_norm(attention.k(encoder_hidden_states).reshape(shape)).transpose(1, 2)
            value = attention.v(encoder_hidden_states).reshape(shape).transpose(1, 2)
            getattr(self, f"cross_key_{index}")[:] = key
            getattr(self, f"cross_value_{index}")[:] = value
            cross.append((key, value))
        hidden, positions = self.emb(token_ids), torch.arange(PROMPT, dtype=torch.int32)
        mask = (self.slots[None] > positions[:, None]).to(hidden.dtype) * -10000
        mask = torch.cat((mask, mask))[None, None]
        audio = self.audio_mask(encoder_length, hidden.dtype)
        return self.blocks(hidden, self.cos[:PROMPT], self.sin[:PROMPT], 0, PROMPT, mask, audio, cross)

    def step(self, token_id, position, encoder_length):
        hidden = self.emb(token_id)
        cos, sin = torch.index_select(self.cos, 0, position), torch.index_select(self.sin, 0, position)
        mask = (self.slots > position).reshape(1, 1, 1, self.slot_count).to(hidden.dtype) * -10000
        return self.blocks(hidden, cos, sin, position, 1, mask, self.audio_mask(encoder_length, hidden.dtype), None)

    def forward(self, *inputs):
        hidden = getattr(self, self.mode)(*inputs)
        logits = F.linear(self.norm(hidden[:, -1:]), self.emb.weight)
        return logits.argmax(-1).to(torch.int32), logits.amax(-1)


def convert(weights, layers, seconds, mode):
    model = FastDecoder(weights, layers, seconds, mode).eval()
    states = model.state_shapes(layers)
    length = torch.tensor([79], dtype=torch.int32)

    def ints(*shape):
        return torch.zeros(shape, dtype=torch.int32)

    def tensor(name, shape):
        return ct.TensorType(name=name, shape=shape, dtype=np.int32)

    if mode == "prefill":
        audio = (1, model.frame_count, HIDDEN)
        example = (ints(1, PROMPT), torch.randn(audio), length)
        inputs = [tensor("token_ids", (1, PROMPT)), ct.TensorType(name="encoder_hidden_states", shape=audio, dtype=np.float32),
                  tensor("encoder_length", (1,))]
    else:
        example = (ints(1, 1), torch.tensor([PROMPT], dtype=torch.int32), length)
        inputs = [tensor("token_id", (1, 1)), tensor("position", (1,)), tensor("encoder_length", (1,))]
    with torch.inference_mode():
        traced = torch.jit.trace(model, example, check_trace=False)
    for name in states:
        if hasattr(traced, name):
            getattr(traced, name).zero_()
    package = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_ONLY,
        inputs=inputs,
        outputs=[ct.TensorType(name="next_token", dtype=np.int32), ct.TensorType(name="max_logit", dtype=np.float32)],
        states=[ct.StateType(wrapped_type=ct.TensorType(shape=shape, dtype=np.float16), name=name) for name, shape in states.items()],
        skip_model_load=True,
    )
    # Tables shared by groups of 16 channels, embedding included. Evenly spaced entries need no clustering.
    return opt.palettize_weights(package, opt.OptimizationConfig(global_config=opt.OpPalettizerConfig(
        mode="uniform", nbits=6, granularity="per_grouped_channel", group_size=16, weight_threshold=4096,
    )))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path, help="Folder with the source model.safetensors and config.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".mlpackage":
        parser.error("Output must be a new .mlpackage path.")

    torch.set_num_threads(4)
    with safe_open(str(args.snapshot / "model.safetensors"), "pt") as source:
        weights = {name: source.get_tensor(name).float() for name in source.keys() if name.startswith(PREFIX)}
    layers = len({name.split(".")[3] for name in weights if name.startswith(PREFIX + "layers.")})
    print(json.dumps({"layers": layers, "windows": SLOTS}), flush=True)

    work = Path(tempfile.mkdtemp(prefix="cohere-fast-decoder-"))
    try:
        descriptor = ct.utils.MultiFunctionDescriptor()
        for seconds in (35, 10, 20):
            for mode in ("prefill", "step"):
                path = work / f"{mode}{seconds}.mlpackage"
                convert(weights, layers, seconds, mode).save(str(path))
                descriptor.add_function(str(path), "main", mode if seconds == 35 else f"{mode}{seconds}")
        descriptor.default_function_name = "step"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        ct.utils.save_multifunction(descriptor, str(args.output))
    finally:
        shutil.rmtree(work)
    size = (args.output / "Data/com.apple.CoreML/weights/weight.bin").stat().st_size
    print(f"Saved {args.output}, {size:,} B of weights")


if __name__ == "__main__":
    main()
