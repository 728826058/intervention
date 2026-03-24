from __future__ import annotations

import argparse
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
MILESTONE_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = SCRIPT_PATH.parents[3]
SRC_ROOT = MILESTONE_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from m0_prompt_lock import (  # noqa: E402
    compute_baseline_summary,
    extract_prompt_lock,
    load_json,
    render_baseline_markdown,
    save_json,
    save_jsonl,
    select_spot_check_manifest,
)
from m0_prompt_lock.core import summarize_spot_check_manifest  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Freeze the M0 prompt lock and baseline summary.')
    parser.add_argument(
        '--baseline-eval-path',
        default=str(REPO_ROOT / 'OCRBench_v2' / 'res_folder' / 'qwen3_vl_8b_instruct.json'),
        help='Existing evaluated OCRBench_v2 results used as the raw-score reference.',
    )
    parser.add_argument(
        '--baseline-rescored-path',
        default=str(REPO_ROOT / 'OCRBench_v2' / 'res_folder' / 'qwen3_vl_8b_instruct_rescored.json'),
        help='Existing rescored OCRBench_v2 results used as the locked baseline.',
    )
    parser.add_argument(
        '--output-dir',
        default=str(MILESTONE_ROOT / 'outputs' / 'prompt_lock_2026-03-24'),
        help='Directory for prompt-lock artifacts.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_path = Path(args.baseline_eval_path)
    rescored_path = Path(args.baseline_rescored_path)
    eval_records = load_json(eval_path)
    rescored_records = load_json(rescored_path)

    prompt_lock = extract_prompt_lock(REPO_ROOT)
    summary_raw = compute_baseline_summary(eval_records, prefer_rescored=False)
    summary_rescored = compute_baseline_summary(rescored_records, prefer_rescored=True)
    manifest = select_spot_check_manifest(eval_records, rescored_records)
    manifest_summary = summarize_spot_check_manifest(manifest)

    save_json(output_dir / 'prompt_lock.json', prompt_lock.__dict__)
    save_json(output_dir / 'baseline_summary_raw.json', summary_raw)
    save_json(output_dir / 'baseline_summary_rescored.json', summary_rescored)
    save_json(output_dir / 'spot_check_manifest_summary.json', manifest_summary)
    save_jsonl(output_dir / 'spot_check_manifest.jsonl', manifest)

    markdown = render_baseline_markdown(
        prompt_lock=prompt_lock,
        summary_raw=summary_raw,
        summary_rescored=summary_rescored,
        manifest_summary=manifest_summary,
        eval_path=eval_path,
        rescored_path=rescored_path,
    )
    (output_dir / 'baseline_lock.md').write_text(markdown, encoding='utf-8')

    print(f'[INFO] prompt lock written to {output_dir / "prompt_lock.json"}')
    print(f'[INFO] baseline markdown written to {output_dir / "baseline_lock.md"}')
    print(f'[INFO] 200-sample manifest written to {output_dir / "spot_check_manifest.jsonl"}')


if __name__ == '__main__':
    main()
