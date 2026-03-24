from __future__ import annotations

import argparse
import sys
from pathlib import Path


MILESTONE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = MILESTONE_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from m2_review.core import (  # noqa: E402
    bootstrap_curated_rows,
    build_review_queue_rows,
    load_jsonl,
    save_json,
    save_jsonl,
    summarize_queue_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Sync the M2 route-conflict review queue from M1 outputs.')
    parser.add_argument(
        '--m1-merged-path',
        default=str(
            REPO_ROOT
            / 'intervention'
            / '2026-03-24_milestone_m1_mechanistic_subset'
            / 'outputs'
            / 'm1_subset_2026-03-24'
            / 'subset_with_evidence.jsonl'
        ),
    )
    parser.add_argument(
        '--output-dir',
        default=str(MILESTONE_ROOT / 'outputs' / 'conflict_review_2026-03-24'),
    )
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    curated_path = output_dir / 'curated_subset_with_evidence.jsonl'
    queue_path = output_dir / 'pending_conflict_queue.jsonl'
    summary_path = output_dir / 'pending_conflict_summary.json'

    if curated_path.exists() and not args.overwrite:
        curated_rows = load_jsonl(curated_path)
    else:
        m1_rows = load_jsonl(Path(args.m1_merged_path).resolve())
        curated_rows = bootstrap_curated_rows(m1_rows)
        save_jsonl(curated_path, curated_rows)

    queue_rows = build_review_queue_rows(curated_rows)
    save_jsonl(queue_path, queue_rows)
    save_json(summary_path, summarize_queue_rows(queue_rows))
    print(summary_path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
