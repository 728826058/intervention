from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoProcessor, HunYuanVLForConditionalGeneration

MILESTONE_ROOT = Path(__file__).resolve().parents[1]
SRC = MILESTONE_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from h0_sidecar.core import (  # noqa: E402
    PARSING_PROMPT,
    SPOTTING_PROMPT,
    append_jsonl,
    build_fused_artifact,
    build_parsing_artifact,
    build_spotting_artifact,
    import_hyocr_utils,
    load_processed_sample_ids,
    resolve_dataset_cache_dir,
    resolve_paths,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run resumable H0 batch generation for one route.')
    parser.add_argument('--repo-root', default='.', help='Repository root path.')
    parser.add_argument('--route', choices=('compatibility', 'spotting', 'parsing', 'fusion'), required=True)
    parser.add_argument('--start-index', type=int, required=True)
    parser.add_argument('--end-index', type=int, required=True)
    parser.add_argument('--output-jsonl', required=True, help='Output JSONL path for this shard.')
    parser.add_argument('--device', default='cuda:0', help='Input tensor device, e.g. cuda:0.')
    parser.add_argument('--device-map', default='cuda:0', help='Transformers device_map, e.g. cuda:0 or auto.')
    parser.add_argument('--dataset-cache-dir', default=str(resolve_dataset_cache_dir(MILESTONE_ROOT)), help='Writable datasets cache directory.')
    parser.add_argument('--max-new-tokens', type=int, default=16384)
    parser.add_argument('--spotting-jsonl', default=None, help='Required for fusion route.')
    parser.add_argument('--parsing-jsonl', default=None, help='Required for fusion route.')
    return parser.parse_args()


def get_input_device(model, requested_device: str | None) -> str:
    if requested_device:
        return requested_device
    try:
        return str(next(model.parameters()).device)
    except StopIteration:
        return 'cuda:0'


def generate_text(model, processor, image, prompt: str, *, device: str | None, max_new_tokens: int) -> str:
    messages = [
        {
            'role': 'user',
            'content': [
                {'type': 'image', 'image': image},
                {'type': 'text', 'text': prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=image, padding=True, return_tensors='pt')
    input_device = get_input_device(model, device)
    inputs = {k: (v.to(input_device) if hasattr(v, 'to') else v) for k, v in inputs.items()}
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs['input_ids'], generated)]
    output = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return output


def load_jsonl_index(path: Path) -> dict[int, dict]:
    index: dict[int, dict] = {}
    if not path.exists():
        return index
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = __import__('json').loads(line)
            sample_id = payload.get('sample_id')
            if isinstance(sample_id, int):
                index[sample_id] = payload
    return index


def run_fusion(args: argparse.Namespace) -> None:
    if not args.spotting_jsonl or not args.parsing_jsonl:
        raise ValueError('fusion route requires --spotting-jsonl and --parsing-jsonl')
    spotting_index = load_jsonl_index(Path(args.spotting_jsonl))
    parsing_index = load_jsonl_index(Path(args.parsing_jsonl))
    output_path = Path(args.output_jsonl)
    processed = load_processed_sample_ids(output_path)
    for sample_id in range(args.start_index, args.end_index):
        if sample_id in processed:
            continue
        spotting_artifact = spotting_index.get(sample_id)
        parsing_artifact = parsing_index.get(sample_id)
        if not spotting_artifact and not parsing_artifact:
            continue
        task_type = (spotting_artifact or parsing_artifact).get('task_type', '')
        question = (spotting_artifact or parsing_artifact).get('question', '')
        fused = build_fused_artifact(
            sample_id=sample_id,
            task_type=task_type,
            question=question,
            spotting_artifact=spotting_artifact,
            parsing_artifact=parsing_artifact,
        )
        append_jsonl(output_path, fused)


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_jsonl).resolve()
    processed = load_processed_sample_ids(output_path)
    if args.route == 'fusion':
        run_fusion(args)
        return

    repo_root = Path(args.repo_root).resolve()
    paths = resolve_paths(repo_root)
    default_cache_dir = resolve_dataset_cache_dir(MILESTONE_ROOT)
    hy_utils = import_hyocr_utils(paths.utils_path)
    cache_dir = Path(args.dataset_cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(str(paths.dataset_path), split='test', cache_dir=str(cache_dir))
    processor = AutoProcessor.from_pretrained(str(paths.model_dir), use_fast=False, trust_remote_code=True)
    model = HunYuanVLForConditionalGeneration.from_pretrained(
        str(paths.model_dir),
        attn_implementation='eager',
        dtype=torch.bfloat16,
        device_map=args.device_map,
    )
    model.eval()

    for sample_id in range(args.start_index, args.end_index):
        if sample_id in processed:
            continue
        sample = dataset[sample_id]
        if args.route == 'compatibility':
            raw_output = generate_text(model, processor, sample['image'], sample['question'], device=args.device, max_new_tokens=args.max_new_tokens)
            payload = {
                'sample_id': sample_id,
                'task_type': sample['type'],
                'question': sample['question'],
                'gold_answers': sample['answers'],
                'route': 'compatibility',
                'prediction': raw_output,
            }
        elif args.route == 'spotting':
            raw_output = generate_text(model, processor, sample['image'], SPOTTING_PROMPT, device=args.device, max_new_tokens=args.max_new_tokens)
            payload = build_spotting_artifact(sample_id=sample_id, sample=sample, raw_output=raw_output, utils_module=hy_utils)
        else:
            raw_output = generate_text(model, processor, sample['image'], PARSING_PROMPT, device=args.device, max_new_tokens=args.max_new_tokens)
            payload = build_parsing_artifact(sample_id=sample_id, sample=sample, raw_output=raw_output, utils_module=hy_utils)
        append_jsonl(output_path, payload)


if __name__ == '__main__':
    main()
