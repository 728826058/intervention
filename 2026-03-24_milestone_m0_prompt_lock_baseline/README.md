# Milestone M0 — Prompt Lock + Baseline Freeze

## Goal
- freeze the current `Qwen3-VL-8B-Instruct` OCRBench_v2 prompt version
- lock the reusable baseline summary from the existing 10k results
- prepare a deterministic 200-sample spot-check that is only used when the prompt changes later

## Structure
- `src/m0_prompt_lock/`: reusable prompt-lock / baseline / drift helpers
- `scripts/run_m0_freeze.py`: generate prompt lock artifacts and the 200-sample manifest
- `scripts/run_m0_spot_check.py`: optional 200-sample rerun for future prompt-drift checks
- `outputs/prompt_lock_2026-03-24/`: generated M0 artifacts

## Freeze command
```bash
python intervention/2026-03-24_milestone_m0_prompt_lock_baseline/scripts/run_m0_freeze.py
```

## Spot-check command
Only use this when `OCRBench_v2/infer_qwen3/run_qwen3_infer.py` changes the locked prompt hash.

```bash
conda run --no-capture-output -n hull python intervention/2026-03-24_milestone_m0_prompt_lock_baseline/scripts/run_m0_spot_check.py --gpu-id 0
```

If the current prompt hash still matches the locked hash, the script exits early and reports that no rerun is needed.
