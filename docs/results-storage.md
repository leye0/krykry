# Persistent results and static dashboard

- New computations write their own JSON only: `python scripts/results_store.py write site/new-result.json`. No historical dashboard artifacts. Incremental Git branch results-store, no force push, only requested blobs read.
- Static Pages workflow exclusively publishes HTML/JS when site code changes; each page reads its own raw JSON. Direct JSON URLs move to https://raw.githubusercontent.com/leye0/krykry/results-store/FILENAME.json; HTML URLs unchanged.
- One-time migration recovers existing published JSON, skips persisted files, refuses deployment if any of the 38 expected files are missing. No recomputation. If a file cannot be recovered, use the exact prior artifact only for that file; then retry migration.
- Legacy experiment workflows become manual-only so a UI update does not retrigger research. Computational dependencies and matrix checkpoints remain explicit. Frozen market/news cache stays unchanged, backups only on miss. No new source data acquisition.
- New experiments: use results_store.py write, narrow code trigger or workflow_dispatch, static HTML reads raw URL. No list of prior artifacts. Raw GitHub content may be briefly cached; no private data or credentials on results-store. JSON below 95 MiB; partition larger results.
