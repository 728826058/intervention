from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable


EN_BUCKET_TO_TYPES = {
    'text_recognition': {'text recognition en', 'fine-grained text recognition en', 'full-page OCR en'},
    'text_detection': {'text grounding en', 'VQA with position en'},
    'text_spotting': {'text spotting en'},
    'relationship_extraction': {'key information extraction en', 'key information mapping en'},
    'element_parsing': {'document parsing en', 'chart parsing en', 'table parsing en', 'formula recognition en'},
    'mathematical_calculation': {'math QA en', 'text counting en'},
    'visual_text_understanding': {'document classification en', 'cognition VQA en', 'diagram QA en'},
    'knowledge_reasoning': {'reasoning VQA en', 'science QA en', 'APP agent en', 'ASCII art classification en'},
}

CN_BUCKET_TO_TYPES = {
    'text_recognition': {'full-page OCR cn'},
    'relationship_extraction': {'key information extraction cn', 'handwritten answer extraction cn'},
    'element_parsing': {'document parsing cn', 'table parsing cn', 'formula recognition cn'},
    'visual_text_understanding': {'cognition VQA cn'},
    'knowledge_reasoning': {'reasoning VQA cn', 'text translation cn'},
}

TASK_TYPE_TO_BUCKET: dict[str, tuple[str, str]] = {}
for bucket_name, task_types in EN_BUCKET_TO_TYPES.items():
    for task_type in task_types:
        TASK_TYPE_TO_BUCKET[task_type] = ('en', bucket_name)
for bucket_name, task_types in CN_BUCKET_TO_TYPES.items():
    for task_type in task_types:
        TASK_TYPE_TO_BUCKET[task_type] = ('cn', bucket_name)

DEFAULT_BUCKET_TARGETS = {
    'en': {
        'text_recognition': 15,
        'text_detection': 15,
        'text_spotting': 15,
        'relationship_extraction': 15,
        'element_parsing': 15,
        'mathematical_calculation': 15,
        'visual_text_understanding': 15,
        'knowledge_reasoning': 15,
    },
    'cn': {
        'text_recognition': 16,
        'relationship_extraction': 16,
        'element_parsing': 16,
        'visual_text_understanding': 16,
        'knowledge_reasoning': 16,
    },
}


@dataclass(frozen=True)
class PromptLock:
    prompt_suffix: str
    prompt_suffix_sha256: str
    infer_script_path: str
    infer_script_sha256: str
    model_path: str
    dataset_path: str
    output_path: str


def compute_sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def compute_sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_qwen_infer_module(repo_root: Path) -> ModuleType:
    infer_script_path = repo_root / 'OCRBench_v2' / 'infer_qwen3' / 'run_qwen3_infer.py'
    spec = importlib.util.spec_from_file_location('ocrbench_v2_qwen_infer', infer_script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Unable to import Qwen infer module from {infer_script_path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract_prompt_lock(repo_root: Path) -> PromptLock:
    module = load_qwen_infer_module(repo_root)
    infer_script_path = repo_root / 'OCRBench_v2' / 'infer_qwen3' / 'run_qwen3_infer.py'
    prompt_suffix = str(module.PROMPT_SUFFIX)
    return PromptLock(
        prompt_suffix=prompt_suffix,
        prompt_suffix_sha256=compute_sha256_text(prompt_suffix),
        infer_script_path=str(infer_script_path),
        infer_script_sha256=compute_sha256_file(infer_script_path),
        model_path=str(module.DEFAULT_MODEL_PATH),
        dataset_path=str(module.DEFAULT_DATASET_PATH),
        output_path=str(module.DEFAULT_OUTPUT_PATH),
    )


def load_json(path: Path) -> Any:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def save_jsonl(path: Path, payloads: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for payload in payloads:
            handle.write(json.dumps(payload, ensure_ascii=False) + '\n')


def resolve_score(record: dict[str, Any], *, prefer_rescored: bool) -> float:
    if prefer_rescored and record.get('rescored_score') is not None:
        return float(record['rescored_score'])
    return float(record['score'])


def split_records_by_bucket(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    buckets: dict[str, dict[str, list[dict[str, Any]]]] = {'en': {}, 'cn': {}}
    for record in records:
        task_type = str(record['type'])
        if task_type not in TASK_TYPE_TO_BUCKET:
            raise ValueError(f'Unknown OCRBench_v2 task type: {task_type}')
        language, bucket_name = TASK_TYPE_TO_BUCKET[task_type]
        buckets[language].setdefault(bucket_name, []).append(record)
    return buckets


def average_score(records: Iterable[dict[str, Any]], *, prefer_rescored: bool) -> float:
    score_list = [resolve_score(record, prefer_rescored=prefer_rescored) for record in records]
    if not score_list:
        raise ValueError('Cannot average an empty record list')
    return sum(score_list) / len(score_list)


def compute_baseline_summary(records: list[dict[str, Any]], *, prefer_rescored: bool) -> dict[str, Any]:
    buckets = split_records_by_bucket(records)

    per_bucket: dict[str, dict[str, dict[str, Any]]] = {'en': {}, 'cn': {}}
    for language, bucket_map in buckets.items():
        for bucket_name, bucket_records in bucket_map.items():
            per_bucket[language][bucket_name] = {
                'average_score': average_score(bucket_records, prefer_rescored=prefer_rescored),
                'count': len(bucket_records),
            }

    overall = {
        'en': sum(item['average_score'] for item in per_bucket['en'].values()) / len(per_bucket['en']),
        'cn': sum(item['average_score'] for item in per_bucket['cn'].values()) / len(per_bucket['cn']),
    }

    per_type: list[dict[str, Any]] = []
    by_type: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_type.setdefault(str(record['type']), []).append(record)

    for task_type, type_records in by_type.items():
        language, bucket_name = TASK_TYPE_TO_BUCKET[task_type]
        per_type.append(
            {
                'type': task_type,
                'language': language,
                'bucket': bucket_name,
                'average_score': average_score(type_records, prefer_rescored=prefer_rescored),
                'count': len(type_records),
            }
        )

    per_type.sort(key=lambda item: (item['average_score'], item['type']))
    return {
        'sample_count': len(records),
        'scoring_field': 'rescored_score' if prefer_rescored else 'score',
        'overall': overall,
        'per_bucket': per_bucket,
        'per_type': per_type,
    }


def select_evenly_spaced(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    if len(records) <= count:
        return list(records)
    positions = [(index * len(records)) // count for index in range(count)]
    return [records[position] for position in positions]


def select_spot_check_manifest(
    eval_records: list[dict[str, Any]],
    rescored_records: list[dict[str, Any]],
    *,
    bucket_targets: dict[str, dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    bucket_targets = DEFAULT_BUCKET_TARGETS if bucket_targets is None else bucket_targets
    eval_by_id = {int(record['id']): record for record in eval_records}
    rescored_by_id = {int(record['id']): record for record in rescored_records}
    bucketed_eval = split_records_by_bucket(eval_records)
    manifest: list[dict[str, Any]] = []

    for language, target_map in bucket_targets.items():
        for bucket_name, target_count in target_map.items():
            bucket_records = sorted(
                bucketed_eval[language].get(bucket_name, []),
                key=lambda item: int(item['id']),
            )
            selected_records = select_evenly_spaced(bucket_records, target_count)
            for record in selected_records:
                sample_id = int(record['id'])
                rescored = rescored_by_id.get(sample_id)
                if rescored is None:
                    raise KeyError(f'Missing rescored record for sample_id={sample_id}')
                manifest.append(
                    {
                        'sample_id': sample_id,
                        'type': record['type'],
                        'language': language,
                        'bucket': bucket_name,
                        'question': record['question'],
                        'baseline_score': float(eval_by_id[sample_id]['score']),
                        'baseline_rescored_score': float(resolve_score(rescored, prefer_rescored=True)),
                    }
                )

    manifest.sort(key=lambda item: item['sample_id'])
    return manifest


def summarize_spot_check_manifest(manifest: list[dict[str, Any]]) -> dict[str, Any]:
    by_bucket: dict[str, dict[str, int]] = {'en': {}, 'cn': {}}
    for record in manifest:
        by_bucket[str(record['language'])].setdefault(str(record['bucket']), 0)
        by_bucket[str(record['language'])][str(record['bucket'])] += 1
    return {
        'sample_count': len(manifest),
        'per_bucket_count': by_bucket,
    }


def compare_spot_check_against_baseline(
    manifest: list[dict[str, Any]],
    evaluated_records: list[dict[str, Any]],
) -> dict[str, Any]:
    manifest_by_id = {int(record['sample_id']): record for record in manifest}
    evaluated_by_id = {int(record['id']): record for record in evaluated_records}

    missing = sorted(sample_id for sample_id in manifest_by_id if sample_id not in evaluated_by_id)
    if missing:
        raise KeyError(f'Spot-check results missing sample ids: {missing[:10]}')

    deltas: list[float] = []
    per_bucket: dict[str, dict[str, list[float]]] = {'en': {}, 'cn': {}}
    per_type: dict[str, list[float]] = {}
    exact_match_count = 0

    for sample_id, reference in manifest_by_id.items():
        evaluated = evaluated_by_id[sample_id]
        delta = float(evaluated['score']) - float(reference['baseline_score'])
        deltas.append(delta)
        per_bucket[reference['language']].setdefault(reference['bucket'], []).append(delta)
        per_type.setdefault(str(reference['type']), []).append(delta)
        if abs(delta) < 1e-9:
            exact_match_count += 1

    def summarize_delta_map(delta_map: dict[str, list[float]]) -> dict[str, dict[str, Any]]:
        return {
            key: {
                'count': len(values),
                'average_delta': sum(values) / len(values),
                'mean_absolute_delta': sum(abs(value) for value in values) / len(values),
            }
            for key, values in sorted(delta_map.items())
        }

    return {
        'sample_count': len(manifest),
        'exact_score_match_rate': exact_match_count / len(manifest),
        'overall_average_delta': sum(deltas) / len(deltas),
        'overall_mean_absolute_delta': sum(abs(value) for value in deltas) / len(deltas),
        'per_bucket': {
            language: summarize_delta_map(delta_map)
            for language, delta_map in per_bucket.items()
        },
        'per_type': summarize_delta_map(per_type),
    }


def render_baseline_markdown(
    *,
    prompt_lock: PromptLock,
    summary_raw: dict[str, Any],
    summary_rescored: dict[str, Any],
    manifest_summary: dict[str, Any],
    eval_path: Path,
    rescored_path: Path,
) -> str:
    weakest_types = summary_rescored['per_type'][:12]
    lines = [
        '# M0 Prompt Lock + Baseline Freeze',
        '',
        '## Locked prompt',
        f'- `PROMPT_SUFFIX_SHA256`: `{prompt_lock.prompt_suffix_sha256}`',
        f'- `run_qwen3_infer.py` SHA256: `{prompt_lock.infer_script_sha256}`',
        f'- infer script: `{prompt_lock.infer_script_path}`',
        f'- baseline eval: `{eval_path}`',
        f'- baseline rescored: `{rescored_path}`',
        '',
        '```text',
        prompt_lock.prompt_suffix,
        '```',
        '',
        '## Baseline overall',
        f"- raw english overall: `{summary_raw['overall']['en']:.3f}`",
        f"- raw chinese overall: `{summary_raw['overall']['cn']:.3f}`",
        f"- rescored english overall: `{summary_rescored['overall']['en']:.3f}`",
        f"- rescored chinese overall: `{summary_rescored['overall']['cn']:.3f}`",
        '',
        '## Weakest rescored task types',
    ]
    for item in weakest_types:
        lines.append(
            f"- `{item['type']}` → `{item['average_score']:.3f}` (bucket=`{item['bucket']}`, count=`{item['count']}`)"
        )

    lines.extend(
        [
            '',
            '## 200-sample prompt spot-check manifest',
            f"- total samples: `{manifest_summary['sample_count']}`",
            f"- english bucket counts: `{manifest_summary['per_bucket_count']['en']}`",
            f"- chinese bucket counts: `{manifest_summary['per_bucket_count']['cn']}`",
            '',
            '## Gate',
            '- if the current prompt hash stays identical, reuse the existing 10k baseline directly',
            '- only run the 200-sample spot-check after a prompt change',
        ]
    )
    return '\n'.join(lines) + '\n'


def render_spot_check_markdown(
    *,
    prompt_changed: bool,
    current_prompt_sha256: str,
    locked_prompt_sha256: str,
    report: dict[str, Any] | None,
) -> str:
    lines = [
        '# M0 Prompt Spot-check',
        '',
        f'- prompt changed: `{prompt_changed}`',
        f'- locked prompt SHA256: `{locked_prompt_sha256}`',
        f'- current prompt SHA256: `{current_prompt_sha256}`',
    ]
    if not prompt_changed:
        lines.extend(
            [
                '',
                'Prompt hash is unchanged, so the 200-sample rerun is not required.',
            ]
        )
        return '\n'.join(lines) + '\n'

    if report is None:
        raise ValueError('report is required when prompt_changed=True')

    lines.extend(
        [
            '',
            '## Drift summary',
            f"- sample count: `{report['sample_count']}`",
            f"- exact score match rate: `{report['exact_score_match_rate']:.3f}`",
            f"- overall average delta: `{report['overall_average_delta']:.4f}`",
            f"- overall mean absolute delta: `{report['overall_mean_absolute_delta']:.4f}`",
        ]
    )
    return '\n'.join(lines) + '\n'
