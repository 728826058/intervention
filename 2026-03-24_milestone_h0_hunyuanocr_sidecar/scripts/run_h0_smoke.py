from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor, HunYuanVLForConditionalGeneration

MILESTONE_ROOT = Path(__file__).resolve().parents[1]
SRC = MILESTONE_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from h0_sidecar.core import (  # noqa: E402
    DEFAULT_SAMPLES,
    PARSING_PROMPT,
    SPOTTING_PROMPT,
    build_fused_artifact,
    build_parsing_artifact,
    build_spotting_artifact,
    import_hyocr_utils,
    resolve_dataset_cache_dir,
    resolve_paths,
    save_json,
    save_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run Milestone H0 HunyuanOCR smoke workflow.')
    parser.add_argument('--repo-root', default='.', help='Repository root path.')
    parser.add_argument('--output-dir', default=str(MILESTONE_ROOT / 'outputs' / 'smoke_2026-03-24'), help='Output directory for smoke artifacts.')
    parser.add_argument('--device', default='cuda:0', help='Input tensor device, e.g. cuda:0.')
    parser.add_argument('--device-map', default='cuda:0', help='Transformers device_map, e.g. cuda:0 or auto.')
    parser.add_argument('--dataset-cache-dir', default=str(resolve_dataset_cache_dir(MILESTONE_ROOT)), help='Writable datasets cache directory.')
    parser.add_argument('--max-new-tokens-recognition', type=int, default=16384)
    parser.add_argument('--max-new-tokens-spotting', type=int, default=16384)
    parser.add_argument('--max-new-tokens-parsing', type=int, default=16384)
    return parser.parse_args()


def get_input_device(model, requested_device: str | None) -> str:
    if requested_device:
        return requested_device
    try:
        return str(next(model.parameters()).device)
    except StopIteration:
        return 'cuda:0'


def generate_text(model, processor, image: Image.Image, prompt: str, *, device: str | None, max_new_tokens: int) -> str:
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


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    paths = resolve_paths(repo_root)
    default_cache_dir = resolve_dataset_cache_dir(MILESTONE_ROOT)
    hy_utils = import_hyocr_utils(paths.utils_path)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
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

    compatibility_sample = dataset[DEFAULT_SAMPLES['compatibility']]
    compatibility_output = generate_text(
        model,
        processor,
        compatibility_sample['image'],
        compatibility_sample['question'],
        device=args.device,
        max_new_tokens=args.max_new_tokens_recognition,
    )
    compatibility_artifact = {
        'sample_id': DEFAULT_SAMPLES['compatibility'],
        'task_type': compatibility_sample['type'],
        'question': compatibility_sample['question'],
        'gold_answers': compatibility_sample['answers'],
        'prediction': compatibility_output,
        'model_dir': str(paths.model_dir),
        'utils_path': str(paths.utils_path),
        'device': args.device,
    }
    save_json(output_dir / 'h000_compatibility_smoke.json', compatibility_artifact)

    spotting_sample = dataset[DEFAULT_SAMPLES['spotting']]
    spotting_output = generate_text(
        model,
        processor,
        spotting_sample['image'],
        SPOTTING_PROMPT,
        device=args.device,
        max_new_tokens=args.max_new_tokens_spotting,
    )
    spotting_artifact = build_spotting_artifact(
        sample_id=DEFAULT_SAMPLES['spotting'],
        sample=spotting_sample,
        raw_output=spotting_output,
        utils_module=hy_utils,
    )
    save_json(output_dir / 'h001_spotting_artifact.json', spotting_artifact)
    vis = hy_utils.draw_text_detection_boxes(spotting_sample['image'], spotting_artifact['processed_response'])
    vis.save(output_dir / 'h001_spotting_visualization.png')

    parsing_sample = dataset[DEFAULT_SAMPLES['parsing']]
    parsing_output = generate_text(
        model,
        processor,
        parsing_sample['image'],
        PARSING_PROMPT,
        device=args.device,
        max_new_tokens=args.max_new_tokens_parsing,
    )
    parsing_artifact = build_parsing_artifact(
        sample_id=DEFAULT_SAMPLES['parsing'],
        sample=parsing_sample,
        raw_output=parsing_output,
        utils_module=hy_utils,
    )
    save_json(output_dir / 'h002_parsing_artifact.json', parsing_artifact)
    save_text(output_dir / 'h002_parsing_oracle_text.md', parsing_artifact['oracle_text'])

    fusion_sample = dataset[DEFAULT_SAMPLES['fusion']]
    fusion_spotting_output = generate_text(
        model,
        processor,
        fusion_sample['image'],
        SPOTTING_PROMPT,
        device=args.device,
        max_new_tokens=args.max_new_tokens_spotting,
    )
    fusion_spotting_artifact = build_spotting_artifact(
        sample_id=DEFAULT_SAMPLES['fusion'],
        sample=fusion_sample,
        raw_output=fusion_spotting_output,
        utils_module=hy_utils,
    )
    fused_artifact = build_fused_artifact(
        sample_id=DEFAULT_SAMPLES['fusion'],
        task_type=fusion_sample['type'],
        question=fusion_sample['question'],
        spotting_artifact=fusion_spotting_artifact,
        parsing_artifact=parsing_artifact,
    )
    save_json(output_dir / 'h003_fused_artifact.json', fused_artifact)
    save_json(output_dir / 'h003_fusion_spotting_sidecar.json', fusion_spotting_artifact)
    fusion_vis = hy_utils.draw_text_detection_boxes(fusion_sample['image'], fusion_spotting_artifact['processed_response'])
    fusion_vis.save(output_dir / 'h003_fusion_spotting_visualization.png')

    summary = {
        'started_at_epoch': started,
        'elapsed_seconds': round(time.time() - started, 2),
        'repo_root': str(repo_root),
        'model_dir': str(paths.model_dir),
        'utils_path': str(paths.utils_path),
        'dataset_path': str(paths.dataset_path),
        'device': args.device,
        'outputs': [
            'h000_compatibility_smoke.json',
            'h001_spotting_artifact.json',
            'h001_spotting_visualization.png',
            'h002_parsing_artifact.json',
            'h002_parsing_oracle_text.md',
            'h003_fused_artifact.json',
            'h003_fusion_spotting_sidecar.json',
            'h003_fusion_spotting_visualization.png',
        ],
    }
    save_json(output_dir / 'h0_smoke_summary.json', summary)


if __name__ == '__main__':
    main()
