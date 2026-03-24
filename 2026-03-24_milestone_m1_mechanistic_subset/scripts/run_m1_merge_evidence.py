from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


MILESTONE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = MILESTONE_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from m1_subset.core import (  # noqa: E402
    build_record_index,
    extract_low_confidence_rows,
    load_jsonl,
    merge_subset_rows,
    save_json,
    save_jsonl,
    summarize_merged_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Merge H0 evidence into the exported M1 subset.')
    default_output_dir = MILESTONE_ROOT / 'outputs' / 'm1_subset_2026-03-24'
    h0_output_root = (
        REPO_ROOT
        / 'intervention'
        / '2026-03-24_milestone_h0_hunyuanocr_sidecar'
        / 'outputs'
        / 'vllm_client_only_2026-03-24'
    )
    parser.add_argument('--output-dir', default=str(default_output_dir), help='Output directory for merged artifacts.')
    parser.add_argument(
        '--subset-manifest-path',
        default=str(default_output_dir / 'subset_manifest.jsonl'),
        help='Path to the M1 subset manifest JSONL.',
    )
    parser.add_argument(
        '--fused-jsonl',
        default=str(h0_output_root / 'fused' / 'h003_fused_00000_09999.jsonl'),
        help='Path to the H0 fused evidence JSONL.',
    )
    parser.add_argument(
        '--spotting-jsonl',
        default=str(h0_output_root / 'spotting' / 'h001_spotting_00000_09999.jsonl'),
        help='Path to the H0 spotting evidence JSONL.',
    )
    parser.add_argument(
        '--parsing-jsonl',
        default=str(h0_output_root / 'parsing' / 'h002_parsing_00000_09999.jsonl'),
        help='Path to the H0 parsing evidence JSONL.',
    )
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing merged artifacts.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    merged_path = output_dir / 'subset_with_evidence.jsonl'
    summary_path = output_dir / 'evidence_merge_summary.json'
    low_confidence_path = output_dir / 'evidence_low_confidence_pool.jsonl'

    if not args.overwrite and (merged_path.exists() or summary_path.exists() or low_confidence_path.exists()):
        raise FileExistsError(f'Output already exists under {output_dir}; pass --overwrite to regenerate.')

    subset_rows = load_jsonl(Path(args.subset_manifest_path).resolve())
    fused_index = build_record_index(load_jsonl(Path(args.fused_jsonl).resolve()), key_field='sample_id')
    spotting_index = build_record_index(load_jsonl(Path(args.spotting_jsonl).resolve()), key_field='sample_id')
    parsing_index = build_record_index(load_jsonl(Path(args.parsing_jsonl).resolve()), key_field='sample_id')

    merged_rows = merge_subset_rows(
        subset_rows=subset_rows,
        fused_index=fused_index,
        spotting_index=spotting_index,
        parsing_index=parsing_index,
    )
    summary = summarize_merged_rows(merged_rows)
    low_confidence_rows = extract_low_confidence_rows(merged_rows)

    save_jsonl(merged_path, merged_rows)
    save_json(summary_path, summary)
    save_jsonl(low_confidence_path, low_confidence_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
