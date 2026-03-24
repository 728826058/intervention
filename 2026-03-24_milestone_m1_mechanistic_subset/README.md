# Milestone M1 — Mechanistic Subset + Evidence Merge

## Goal
- export the fixed `1000`-sample mechanistic subset (`800 core + 200 controls`)
- merge `H0` HunyuanOCR evidence into that subset for downstream review and diagnosis

## Structure
- `src/m1_subset/`: reusable subset-selection and evidence-merge helpers
- `scripts/run_m1_export_subset.py`: generate the `R002` subset manifest
- `scripts/run_m1_merge_evidence.py`: generate the `R003` merged evidence artifact
- `tests/test_m1_core.py`: pure-logic pytest coverage for selection and review heuristics
- `outputs/m1_subset_2026-03-24/`: generated M1 artifacts

## Export command
```bash
python intervention/2026-03-24_milestone_m1_mechanistic_subset/scripts/run_m1_export_subset.py --overwrite
```

## Evidence merge command
```bash
python intervention/2026-03-24_milestone_m1_mechanistic_subset/scripts/run_m1_merge_evidence.py --overwrite
```

## Output files
- `subset_manifest.jsonl`: the stratified `1000`-sample mechanistic subset
- `subset_manifest_summary.json`: split/type counts and score summary
- `subset_with_evidence.jsonl`: subset rows merged with H0 fused/spotting/parsing evidence
- `evidence_merge_summary.json`: coverage and review summary
- `evidence_low_confidence_pool.jsonl`: rows requiring manual follow-up first

## Evidence policy
- `high`: both `support_boxes` and `oracle_text` exist
- `medium`: exactly one side exists
- `low`: fused evidence missing, both sides empty, or a parsing-heavy route conflict is detected

## Review policy
- flag all `low` confidence rows
- additionally flag parsing-heavy rows where spotting exists but oracle text is too short
- keep `review_reason` as a pipe-delimited stable code list for downstream audit
