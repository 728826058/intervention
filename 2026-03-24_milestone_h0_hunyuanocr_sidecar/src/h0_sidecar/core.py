from __future__ import annotations

import importlib.util
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any


DEFAULT_SAMPLES = {
    'compatibility': 8600,
    'spotting': 9400,
    'parsing': 4100,
    'fusion': 4100,
}

SPOTTING_PROMPT = 'Detect and recognize text in the image, and output the text coordinates in a formatted manner.'
PARSING_PROMPT = (
    'Extract all information from the main body of the document image and represent it in markdown format, '
    'ignoring headers and footers. Tables should be expressed in HTML format, formulas in the document should '
    'be represented using LaTeX format, and the parsing should be organized according to the reading order.'
)


@dataclass(frozen=True)
class ResolvedPaths:
    repo_root: Path
    model_dir: Path
    utils_path: Path
    dataset_path: Path


def resolve_paths(repo_root: Path) -> ResolvedPaths:
    repo_root = repo_root.resolve()
    return ResolvedPaths(
        repo_root=repo_root,
        model_dir=repo_root / 'HunyuanOCR' / 'HunyuanOCR_model',
        utils_path=repo_root / 'HunyuanOCR' / 'Hunyuan-OCR-master' / 'utils.py',
        dataset_path=Path(
            '/home/sunlx24/dir_dev/huggingface_cache/hub/'
            'datasets--ling99--OCRBench_v2/snapshots/c7e7cdf23bdb6774661e9b0caf0d9935a42feb8b'
        ),
    )




def resolve_dataset_cache_dir(milestone_root: Path) -> Path:
    return milestone_root / '.cache' / 'datasets'

def import_hyocr_utils(utils_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location('hyocr_utils', utils_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Unable to load utils from {utils_path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_denormalized_spotting_entries(response: str) -> list[dict[str, Any]]:
    pattern = re.compile(r'(.*?)(\((\d+),(\d+)\),\((\d+),(\d+)\))')
    entries: list[dict[str, Any]] = []
    for match in pattern.finditer(response):
        text = (match.group(1) or '').strip()
        if not text:
            continue
        x1 = int(match.group(3))
        y1 = int(match.group(4))
        x2 = int(match.group(5))
        y2 = int(match.group(6))
        entries.append({'text': text, 'box': [x1, y1, x2, y2]})
    return entries


def build_spotting_artifact(*, sample_id: int, sample: dict[str, Any], raw_output: str, utils_module: ModuleType) -> dict[str, Any]:
    clean_output = utils_module.clean_repeated_substrings(raw_output)
    processed_output = utils_module.process_spotting_response(clean_output, sample['image'].width, sample['image'].height)
    entries = parse_denormalized_spotting_entries(processed_output)
    return {
        'sample_id': sample_id,
        'task_type': sample['type'],
        'question': sample['question'],
        'gold_answers': sample['answers'],
        'route': 'spotting',
        'raw_output': raw_output,
        'clean_output': clean_output,
        'processed_response': processed_output,
        'entries': entries,
        'support_boxes': [entry['box'] for entry in entries],
        'support_text': [entry['text'] for entry in entries],
        'image_size': {'width': sample['image'].width, 'height': sample['image'].height},
    }


def build_parsing_artifact(*, sample_id: int, sample: dict[str, Any], raw_output: str, utils_module: ModuleType) -> dict[str, Any]:
    clean_output = utils_module.clean_repeated_substrings(raw_output)
    return {
        'sample_id': sample_id,
        'task_type': sample['type'],
        'question': sample['question'],
        'gold_answers': sample['answers'],
        'route': 'parsing',
        'raw_output': raw_output,
        'oracle_text': clean_output,
        'oracle_structured': None,
    }


def build_fused_artifact(
    *,
    sample_id: int,
    task_type: str,
    question: str,
    spotting_artifact: dict[str, Any] | None,
    parsing_artifact: dict[str, Any] | None,
) -> dict[str, Any]:
    if spotting_artifact:
        support_boxes = spotting_artifact.get('support_boxes') or [entry['box'] for entry in spotting_artifact.get('entries', [])]
        support_text = spotting_artifact.get('support_text') or [entry['text'] for entry in spotting_artifact.get('entries', [])]
    else:
        support_boxes = []
        support_text = []
    oracle_text = parsing_artifact.get('oracle_text') if parsing_artifact else None
    return {
        'sample_id': sample_id,
        'task_type': task_type,
        'question': question,
        'support_boxes': support_boxes,
        'support_text': support_text,
        'oracle_text': oracle_text,
        'evidence_source': 'fused' if spotting_artifact and parsing_artifact else ('spotting' if spotting_artifact else 'parsing'),
        'spotting_artifact_present': spotting_artifact is not None,
        'parsing_artifact_present': parsing_artifact is not None,
    }


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')



def load_processed_sample_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()
    processed: set[int] = set()
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            sample_id = payload.get('sample_id')
            if isinstance(sample_id, int):
                processed.add(sample_id)
    return processed


def append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + '\n')
