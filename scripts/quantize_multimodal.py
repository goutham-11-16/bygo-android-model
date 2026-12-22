#!/usr/bin/env python3
"""Quantize 2D linear weights of multimodal-BF16.gguf to Q8_0 or Q4_0.

Keeps all norms, biases, pos_embed, task slots, and embedding/decision heads
in their original BF16/F32 precision to preserve retrieval and decision accuracy.
"""

import argparse
import os
import sys
import numpy as np

GGUF_PY = "/home/goutham/.cache/wepm-gguf/37b0f9c36ae910c5a445b3934e840084ebc9b132/llama.cpp/gguf-py"
sys.path.insert(0, GGUF_PY)

from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType  # noqa: E402
from gguf.quants import quantize  # noqa: E402


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    u32 = raw_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def should_quantize(name: str, shape, ttype) -> bool:
    if ttype != GGMLQuantizationType.BF16:
        return False
    if len(shape) != 2:
        return False
    if int(shape[0]) % 32 != 0:
        return False
    # Only quantize heavy vision tower & merger linear weights
    return (
        name.startswith("model.visual.blocks.") and name.endswith(".weight")
        and (".attn.qkv." in name or ".attn.proj." in name or ".mlp.linear_fc" in name)
    ) or (
        name.startswith("model.visual.merger.linear_fc") and name.endswith(".weight")
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_gguf")
    ap.add_argument("output_gguf")
    ap.add_argument("--type", choices=["Q8_0", "Q4_0"], default="Q8_0")
    args = ap.parse_args()

    target_type = GGMLQuantizationType.Q8_0 if args.type == "Q8_0" else GGMLQuantizationType.Q4_0
    reader = GGUFReader(args.input_gguf)

    arch = "wepm_multimodal"
    if "general.architecture" in reader.fields:
        arch = reader.fields["general.architecture"].contents()
    writer = GGUFWriter(args.output_gguf, arch)

    # Copy metadata KV pairs
    for k, field in reader.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        try:
            writer.add_key_value(k, field.contents(), field.types[0])
        except Exception:
            pass

    quant_count = 0
    orig_bytes = 0
    new_bytes = 0

    for t in reader.tensors:
        raw = t.data
        orig_bytes += raw.nbytes
        if should_quantize(t.name, t.shape, t.tensor_type):
            f32 = bf16_to_f32(raw.view(np.uint16)).reshape(tuple(reversed(t.shape)))
            qdata = quantize(f32, target_type)
            writer.add_tensor(t.name, qdata, raw_dtype=target_type)
            new_bytes += qdata.nbytes
            quant_count += 1
        else:
            writer.add_tensor(t.name, raw, raw_dtype=t.tensor_type)
            new_bytes += raw.nbytes

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"Quantized {quant_count}/{len(reader.tensors)} tensors to {args.type}")
    print(f"Input:  {orig_bytes / (1024*1024):.1f} MiB -> {args.input_gguf}")
    print(f"Output: {new_bytes / (1024*1024):.1f} MiB ({os.path.getsize(args.output_gguf)/(1024*1024):.1f} MiB on disk) -> {args.output_gguf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
