# Security and trade-secret boundary

This package is an allowlisted publication surface, not a copy of the private repository.

## Explicitly excluded

- `benchmarks/visorengine.py` and every other VisorEngine adapter implementation
- `visorai_engine/`, extension source code, private prompts and reward/search logic
- generated Python, notebooks, task contracts, selector traces and session directories
- raw model responses and reasoning traces
- provider exceptions, absolute workstation paths and API request diagnostics
- `.env`, API keys, account identifiers and billing records
- benchmark-development archives and intermediate result sets

The word “VisorEngine” appears in documentation and sanitized result tables. That identifies the
evaluated product but reveals no implementation.

## Published result allowlist

Per-task result files may contain only identifiers, public dataset names, public metrics,
success flags, token/cost/time totals, provider model identifiers, run IDs, and split metadata.
VisorEngine’s selected internal model is replaced with `redacted` in the OpenML snapshot.

## Before every public push

1. Regenerate sanitized snapshots from the private repository.
2. Run `python scripts/verify_release.py`.
3. Review `git diff --cached` manually.
4. Confirm that `.env`, raw `results.csv`, `attempts.csv`, downloaded InfiAgent data and OpenML
   caches are not staged.
5. Use the hosting provider’s secret-scanning and push-protection features as a second line of
   defense.

No security scanner can prove that business logic is non-sensitive. The final staged diff still
requires a human owner review.
