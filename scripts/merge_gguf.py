#!/usr/bin/env python3
"""Merge language GGUF and multimodal GGUF into one single standard GGUF file.

All language metadata (tokenizer, architecture, chat template) is preserved
first so llama.cpp loads it directly, and all non-overlapping multimodal tensors
(vision tower, merger, MGVB, embedding/decision slots & heads) are appended.
"""

import argparse
import os
import sys

GGUF_PY = "/home/goutham/.cache/wepm-gguf/37b0f9c36ae910c5a445b3934e840084ebc9b132/llama.cpp/gguf-py"
sys.path.insert(0, GGUF_PY)

from gguf import GGUFReader, GGUFWriter  # noqa: E402


def copy_fields(writer: GGUFWriter, reader: GGUFReader, skip_keys: set[str]) -> set[str]:
    copied = set()
    for k, field in reader.fields.items():
        if k.startswith("GGUF.") or k in skip_keys:
            continue
        try:
            sub_type = field.types[1] if len(field.types) > 1 else None
            writer.add_key_value(k, field.contents(), field.types[0], sub_type=sub_type)
            copied.add(k)
        except Exception as exc:
            print(f"Warning: skipped KV {k}: {exc}")
    return copied


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("language_gguf")
    ap.add_argument("multimodal_gguf")
    ap.add_argument("output_gguf")
    args = ap.parse_args()

    print(f"Reading language GGUF:   {args.language_gguf}")
    lang = GGUFReader(args.language_gguf)
    print(f"Reading multimodal GGUF: {args.multimodal_gguf}")
    mm = GGUFReader(args.multimodal_gguf)

    lang_names = {t.name for t in lang.tensors}
    mm_names = {t.name for t in mm.tensors}
    overlap = lang_names & mm_names
    if overlap:
        raise RuntimeError(f"Tensor name overlap detected ({len(overlap)}): {sorted(overlap)[:10]}")

    arch = lang.fields["general.architecture"].contents()
    writer = GGUFWriter(args.output_gguf, arch)

    # Preserve all language metadata (llama.cpp needs tokenizer + arch KV pairs)
    copied = copy_fields(writer, lang, {"general.architecture"})
    # Append non-conflicting multimodal metadata under their own keys
    copy_fields(writer, mm, {"general.architecture"} | copied)
    # Record single-file marker
    writer.add_bool("bygo.single_file", True)

    for t in lang.tensors:
        writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    for t in mm.tensors:
        writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)

    print(f"Writing {len(lang.tensors) + len(mm.tensors)} tensors to {args.output_gguf}...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mib = os.path.getsize(args.output_gguf) / (1024 * 1024)
    print(f"Done! Single file size: {size_mib:.1f} MiB ({size_mib/1024:.2f} GiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
