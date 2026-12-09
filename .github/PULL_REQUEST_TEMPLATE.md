## Summary
- **Target:** <!-- `st-knn` / `bvh8` / `new backend` / `bugfix` / `docs` -->
- **Idea (1–3 sentences):** <!-- What did you change and why does it help? -->
- **Co-Author Name / Handle:** <!-- How you'd like to be credited in AUTHORS.md & the paper -->

## Benchmark Results (`bash scripts/score.sh` or `bash scripts/score_cuda.sh --device-only`)
- **Hardware:** <!-- e.g., Apple M5 / NVIDIA RTX 4090 -->

### Before (`main`)
<!-- Paste the Overall PR Summary table from `main` -->

### After (this PR)
<!-- Paste the Overall PR Summary table from your branch -->

## Checklist
- [ ] `Invalid == 0` on all 12 Suite v3 scenarios
- [ ] Updated both Metal and CUDA backends (if changing `st-knn` or `bvh8` algorithm)
- [ ] Did not modify `Oracle.swift` / `main.swift` / `oracle.hpp` / `main.cpp` (unless this is an explicit oracle bugfix PR)
- [ ] Did not copy benchmark scenes into a harness or baseline — they live in `bench/scenes.hpp` (C++) and `Sources/fcd-bench/SuiteScenes.swift` (Swift)
- [ ] Algorithm is general (no scene-specific heuristics or hardcoded mesh dimensions)
