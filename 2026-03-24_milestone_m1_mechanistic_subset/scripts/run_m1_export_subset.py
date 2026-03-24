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
    build_manifest_rows,
    load_json,
    save_json,
    save_jsonl,
    select_subset_records,
    summarize_manifest_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Export the M1 mechanistic subset manifest.')
    parser.add_argument(
        '--baseline-path',
        default=str(REPO_ROOT / 'OCRBench_v2' / 'res_folder' / 'qwen3_vl_8b_instruct_rescored.json'),
        help='Path to the rescored baseline JSON.',
    )
    parser.add_argument(
        '--output-dir',
        default=str(MILESTONE_ROOT / 'outputs' / 'm1_subset_2026-03-24'),
        help='Output directory for the M1 subset artifacts.',
    )
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing manifest artifacts.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    manifest_path = output_dir / 'subset_manifest.jsonl'
    summary_path = output_dir / 'subset_manifest_summary.json'

    if not args.overwrite and (manifest_path.exists() or summary_path.exists()):
        raise FileExistsError(f'Output already exists under {output_dir}; pass --overwrite to regenerate.')

    baseline_records = load_json(Path(args.baseline_path).resolve())
    selected_records = select_subset_records(baseline_records)
    manifest_rows = build_manifest_rows(selected_records)
    summary = summarize_manifest_rows(manifest_rows)

    save_jsonl(manifest_path, manifest_rows)
    save_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
