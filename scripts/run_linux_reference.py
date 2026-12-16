#!/usr/bin/env python3
"""Run all 7 reference inference tasks using Tencent's official UniModelGGUF runtime."""

import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_INF = REPO_ROOT / "upstream" / "WePocketModel" / "inference"
sys.path.insert(0, str(UPSTREAM_INF))

from gguf_runtime import UniModelGGUF  # noqa: E402

MODEL_DIR = Path("/home/goutham/Personal Files/WePocketModel_assets/WePocketModel1.0-2B-GGUF")
OUT_DIR = REPO_ROOT / "tests" / "reference"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Create a deterministic synthetic PNG image with clear shapes + OCR text
img_path = OUT_DIR / "sample_image.png"
img = Image.new("RGB", (512, 512), color=(240, 244, 248))
draw = ImageDraw.Draw(img)
draw.rectangle([40, 40, 220, 220], fill=(220, 50, 50), outline=(0, 0, 0), width=3)
draw.ellipse([270, 60, 460, 250], fill=(40, 120, 220), outline=(0, 0, 0), width=3)
draw.text((60, 320), "WEPM 2026", fill=(10, 10, 10))
draw.text((60, 360), "ANDROID NDK", fill=(10, 10, 10))
img.save(img_path)

# Save sample inputs
inputs = {
    "text_gen": [{"type": "text", "text": "What is the capital of France? Answer in one short sentence."}],
    "image_vqa": [
        {"type": "image", "path": str(img_path)},
        {"type": "text", "text": "Describe the shapes, colors, and text visible in this image."},
    ],
    "text_embed": [{"type": "text", "text": "A red square and a blue circle on a light background."}],
    "image_embed": [{"type": "image", "path": str(img_path)}],
    "decision_choice": {
        "state": "The user wants to open a local PDF invoice.",
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "Select the best action.",
                "criteria": {
                    "open_pdf": "Open the PDF viewer",
                    "play_music": "Play an audio track",
                    "send_email": "Compose a new email",
                },
            }
        },
    },
    "decision_score": {
        "state": "Battery level is 12% and charger is disconnected.",
        "questions": {
            "q": {
                "type": "score",
                "instructions": "Rate the urgency of enabling battery saver.",
                "criteria": ["Low urgency", "Moderate urgency", "High urgency"],
            }
        },
    },
    "decision_noul": {
        "state": "The file 'report_final.pdf' was downloaded successfully.",
        "questions": {
            "q": {
                "type": "noul",
                "instructions": "Did the file download succeed?",
            }
        },
    },
}

(OUT_DIR / "inputs.json").write_text(json.dumps(inputs, indent=2))

print("Loading UniModelGGUF (Q4_K_M + multimodal-BF16)...")
rt = UniModelGGUF(MODEL_DIR, variant="q4", context_size=4096, threads=8)
try:
    results = {}
    print("1/7 Running text generation...")
    results["text_gen"] = rt.generate(inputs["text_gen"], max_new_tokens=48)
    print("  ->", results["text_gen"]["text"])

    print("2/7 Running image VQA...")
    results["image_vqa"] = rt.generate(inputs["image_vqa"], max_new_tokens=64)
    print("  ->", results["image_vqa"]["text"])

    print("3/7 Running text embedding...")
    results["text_embed"] = rt.embed(inputs["text_embed"])
    print("  -> dims:", list(results["text_embed"]["embeddings"].keys()))

    print("4/7 Running image embedding...")
    results["image_embed"] = rt.embed(inputs["image_embed"])
    print("  -> dims:", list(results["image_embed"]["embeddings"].keys()))

    print("5/7 Running decision: choice...")
    results["decision_choice"] = rt.decide(inputs["decision_choice"])
    print("  ->", results["decision_choice"]["answers"])

    print("6/7 Running decision: score...")
    results["decision_score"] = rt.decide(inputs["decision_score"])
    print("  ->", results["decision_score"]["answers"])

    print("7/7 Running decision: noul (binary)...")
    results["decision_noul"] = rt.decide(inputs["decision_noul"])
    print("  ->", results["decision_noul"]["answers"])

    (OUT_DIR / "outputs.json").write_text(json.dumps(results, indent=2))
    print(f"Saved all 7 reference outputs to {OUT_DIR / 'outputs.json'}")
finally:
    rt.close()
