# Offline Model Package Imports Layout

Place or extract verified offline model bundles into app-private storage (`filesDir/wepm_models/WePocketModel1.0-2B-GGUF/`) containing the files listed in `../manifest.json`, and validate SHA-256 checksums before calling `nativeInitialize(modelDirectory, config)`.
