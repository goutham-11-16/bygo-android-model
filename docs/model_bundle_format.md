# Model Bundle Format & Packaging (`packaging/`)

See `packaging/manifest.json` for the machine-readable manifest.

## Required Bundle Files (`WePocketModel1.0-2B-GGUF`)
- `language-Q4_K_M.gguf` (`1,274,395,392` bytes, SHA-256 `3d6cdcdbc5141e70616867f62146203fb47dab6fe9394914aff9e1bc89094f1a`)
- `multimodal-BF16.gguf` (`702,270,528` bytes, SHA-256 `85ef93b7f5205ec1d82c51d286d9effc4057119b98223e4111319c5e24374b1f`)
- `tokenizer.json` (`19,989,343` bytes, SHA-256 `87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4`)
- `bundle.json`, `config.json`, `processor_config.json`, `tokenizer_config.json`, `chat_template.jinja`

Total bundle size: **1,996,669,148 bytes (~1.86 GiB)**.

## Directory Structure
- `packaging/manifest.json`: Canonical bundle manifest with revision, sizes, SHA-256 checksums, ABI, and licensing.
- `packaging/play_store/`: Reserved for future Play Asset Delivery descriptors.
- `packaging/offline_bundle/`: Instructions/layout for sideloaded offline model packages.
- `packaging/resumable/`: Staging layout for HTTP Range resumable downloads.
