# Release notes

## 1.2.0 candidate
- Add explicit model-free supplied timing JSON, validated ASS/LRC/timeline output.
- Add offline local WAV known-text alignment example and standalone FIFO local queue example.
- Preserve MMS baseline and optional fine-tuned model routing, multilingual alignment and fallback, dual-track/translation, safeguards, and optional opt-in upload.
- Default max duration remains 900 seconds per latest implementation. Sanitize upload failure summaries; retain existing user fixes.
- Optional custom checkpoint acquisition requires explicit repository and opt-in.
- Remove bundled real lyric fixtures and private release diagnostics; replace with original synthetic text; no media/models/private credentials included.
