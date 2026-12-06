## Summary
<!-- Briefly describe what this PR implements or fixes and why. -->

## Related Issue(s)
<!-- Link the ticket(s) this PR resolves, e.g. Closes #4 -->
Closes #

## Module Scope
<!-- Check the module(s) touched by this PR (see src/README.md for ownership boundaries) -->
- [ ] Shared Foundation (`src/contracts.py`, `scripts/`, docs)
- [ ] Dev 1 — Tracking (`src/tracking/`, `tests/test_tracking.py`)
- [ ] Dev 2 — Scene & Lasso (`src/scene/`, `tests/test_scene.py`)
- [ ] Dev 3 — Auto-Shape (`src/shapes/`, `tests/test_shapes.py`)
- [ ] Dev 4 — UI, Capture & Face Emoji (`src/ui/`, `src/capture/`, `src/face/`, `run.py`)

## Changes
- 
- 

## Verification
- [ ] `uv run pytest tests/ -v` (or `pytest tests/ -v`) passes 100% locally
- [ ] Module-specific unit tests added/updated and passing
- [ ] `uv run python scripts/setup_models.py --check` passes (if models/setup touched)
- [ ] Manual / sandbox / headless smoke test verified (`uv run python run.py --demo --save-frames 5` or module mouse sandbox)
- [ ] Zero imports from `src.legacy_*` in new v2 modules
- [ ] Changes stay strictly within owned module boundaries (no unintended edits to `src/contracts.py` or other modules)

## Screenshots / Notes (Optional)
<!-- Attach Clean Capture PNGs, Debug HUD screenshots, or review notes if applicable. -->
