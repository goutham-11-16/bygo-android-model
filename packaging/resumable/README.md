# Resumable Downloads Layout

Reserved for HTTP Range (`-C -` / `Content-Range`) resumable download staging (`*.part` temporary files verified against `../manifest.json` SHA-256 before atomic rename into the active model directory).
