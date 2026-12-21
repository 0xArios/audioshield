# Audio Shield pivot (Astra verdict 2026-12-21)
Research toolkit + local reviewed interval redaction. NOT confidentiality, NOT inaudibility guarantee, WER != privacy.
Findings: tiny/base fail on reference clip, medium resistant, Gemini perfect on one clip, generator/universal failed.
New: scripts/shield_common.py, measure_export.py (final-file metrics, energy-matched control), redact.py (manual/term intervals, human review gate, silence/tone, verify), kill_test.py (12-clip thresholds). Tests: tests/test_pivot.py 11/11 (run without pytest via harness; pytest if available).
Usage: python3 scripts/redact.py review in.wav --work work/ ; edit work/review.json (decisions, manual_intervals, reviewer declarations true); python3 scripts/redact.py apply --work work/ --output out.wav --listened-to-preview
