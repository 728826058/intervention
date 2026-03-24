from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


SCRIPT_PATH = Path(__file__).resolve()
MILESTONE_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = SCRIPT_PATH.parents[3]
SRC_ROOT = MILESTONE_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from m0_prompt_lock import (  # noqa: E402
    compare_spot_check_against_baseline,
    extract_prompt_lock,
    load_json,
    load_jsonl,
    render_spot_check_markdown,
    save_json,
)
from m0_prompt_lock.core import load_qwen_infer_module  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run the optional M0 prompt-drift spot-check.')
    parser.add_argument('--gpu-id', type=int, default=0, help='GPU id for the spot-check run.')
    parser.add_argument('--model-path', default=None, help='Override the Qwen model path.')
    parser.add_argument('--dataset-path', default=None, help='Override the OCRBench_v2 dataset path.')
    parser.add_argument('--manifest-path', default=str(MILESTONE_ROOT / 'outputs' / 'prompt_lock_2026-03-24' / 'spot_check_manifest.jsonl'))
    parser.add_argument('--prompt-lock-path', default=str(MILESTONE_ROOT / 'outputs' / 'prompt_lock_2026-03-24' / 'prompt_lock.json'))
    parser.add_argument('--output-dir', default=str(MILESTONE_ROOT / 'outputs' / 'prompt_lock_2026-03-24' / 'spot_check_run'))
    parser.add_argument('--save-every', type=int, default=10)
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--dtype', choices=('auto', 'float16', 'bfloat16', 'float32'), default='auto')
    parser.add_argument('--attn-implementation', default=None)
    parser.add_argument('--do-sample', action='store_true')
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--top-p', type=float, default=0.9)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--force-run', action='store_true', help='Run even if the prompt hash is unchanged.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qwen_infer = load_qwen_infer_module(REPO_ROOT)
    locked_prompt = load_json(Path(args.prompt_lock_path))
    current_prompt = extract_prompt_lock(REPO_ROOT)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt_changed = current_prompt.prompt_suffix_sha256 != locked_prompt['prompt_suffix_sha256']
    if not prompt_changed and not args.force_run:
        markdown = render_spot_check_markdown(
            prompt_changed=False,
            current_prompt_sha256=current_prompt.prompt_suffix_sha256,
            locked_prompt_sha256=str(locked_prompt['prompt_suffix_sha256']),
            report=None,
        )
        (output_dir / 'spot_check_report.md').write_text(markdown, encoding='utf-8')
        save_json(
            output_dir / 'spot_check_report.json',
            {
                'prompt_changed': False,
                'locked_prompt_sha256': locked_prompt['prompt_suffix_sha256'],
                'current_prompt_sha256': current_prompt.prompt_suffix_sha256,
                'rerun_required': False,
            },
        )
        print('[INFO] prompt hash unchanged; skipping spot-check rerun')
        return

    from datasets import load_dataset
    from tqdm import tqdm

    qwen_infer.set_offline_environment(args.gpu_id)
    manifest = load_jsonl(Path(args.manifest_path))
    dataset_path = args.dataset_path or current_prompt.dataset_path
    model_path = args.model_path or current_prompt.model_path
    dataset = load_dataset(dataset_path, split='test')
    sample_index_by_id = {int(sample_id): index for index, sample_id in enumerate(dataset['id'])}

    predictions_path = output_dir / 'spot_check_predictions.json'
    evaluated_path = output_dir / 'spot_check_eval.json'
    existing_records = {} if args.overwrite else qwen_infer.load_existing_records(predictions_path)
    records_by_id = dict(existing_records)

    qwen_args = argparse.Namespace(
        gpu_id=args.gpu_id,
        model_path=model_path,
        dataset_path=dataset_path,
        output_path=str(predictions_path),
        save_every=args.save_every,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
        overwrite=args.overwrite,
    )
    model, processor = qwen_infer.load_model_and_processor(qwen_args)
    generation_kwargs = qwen_infer.prepare_generation_kwargs(qwen_args)

    processed_count = 0
    skipped_count = 0
    failed_count = 0
    started_at = time.time()

    for manifest_record in tqdm(manifest, desc='M0 spot-check', total=len(manifest)):
        sample_id = int(manifest_record['sample_id'])
        current_record = records_by_id.get(sample_id)
        if current_record is not None and qwen_infer.has_valid_prediction(current_record) and not args.overwrite:
            skipped_count += 1
            continue

        sample_index = sample_index_by_id[sample_id]
        sample = dataset[sample_index]
        try:
            prediction = qwen_infer.generate_prediction(sample, model, processor, generation_kwargs)
        except Exception as exc:
            failed_count += 1
            prediction = ''
            print(f'[WARN] sample_id={sample_id} failed: {exc}')

        records_by_id[sample_id] = qwen_infer.build_output_record(sample, prediction=prediction)
        processed_count += 1
        if processed_count % args.save_every == 0:
            qwen_infer.save_records(records_by_id, predictions_path)

    qwen_infer.save_records(records_by_id, predictions_path)
    evaluation_runner = qwen_infer.load_evaluation_runner()
    evaluation_runner(str(predictions_path), str(evaluated_path))

    evaluated_records = load_json(evaluated_path)
    report = compare_spot_check_against_baseline(manifest, evaluated_records)
    elapsed_seconds = time.time() - started_at
    report.update(
        {
            'prompt_changed': True,
            'locked_prompt_sha256': locked_prompt['prompt_suffix_sha256'],
            'current_prompt_sha256': current_prompt.prompt_suffix_sha256,
            'processed_count': processed_count,
            'skipped_count': skipped_count,
            'failed_count': failed_count,
            'elapsed_seconds': elapsed_seconds,
        }
    )
    save_json(output_dir / 'spot_check_report.json', report)
    markdown = render_spot_check_markdown(
        prompt_changed=True,
        current_prompt_sha256=current_prompt.prompt_suffix_sha256,
        locked_prompt_sha256=str(locked_prompt['prompt_suffix_sha256']),
        report=report,
    )
    (output_dir / 'spot_check_report.md').write_text(markdown, encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
