from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


CORE_TYPE_TARGETS: dict[str, int] = {
    'chart parsing en': 100,
    'document parsing en': 100,
    'document parsing cn': 70,
    'table parsing en': 100,
    'table parsing cn': 70,
    'full-page OCR en': 50,
    'full-page OCR cn': 50,
    'math QA en': 70,
    'formula recognition en': 50,
    'formula recognition cn': 30,
    'text spotting en': 50,
    'text grounding en': 30,
    'VQA with position en': 30,
}

CONTROL_TYPE_TARGETS: dict[str, int] = {
    'reasoning VQA en': 40,
    'reasoning VQA cn': 20,
    'key information extraction en': 40,
    'key information extraction cn': 30,
    'fine-grained text recognition en': 20,
    'text recognition en': 30,
    'APP agent en': 20,
}

TASK_TYPE_TO_BUCKET = {
    'chart parsing en': 'element_parsing',
    'document parsing en': 'element_parsing',
    'document parsing cn': 'element_parsing',
    'table parsing en': 'element_parsing',
    'table parsing cn': 'element_parsing',
    'full-page OCR en': 'text_recognition',
    'full-page OCR cn': 'text_recognition',
    'math QA en': 'mathematical_calculation',
    'formula recognition en': 'element_parsing',
    'formula recognition cn': 'element_parsing',
    'text spotting en': 'text_spotting',
    'text grounding en': 'text_detection',
    'VQA with position en': 'text_detection',
    'reasoning VQA en': 'knowledge_reasoning',
    'reasoning VQA cn': 'knowledge_reasoning',
    'key information extraction en': 'relationship_extraction',
    'key information extraction cn': 'relationship_extraction',
    'fine-grained text recognition en': 'text_recognition',
    'text recognition en': 'text_recognition',
    'APP agent en': 'knowledge_reasoning',
}

PARSING_HEAVY_TASK_TYPES = {
    'chart parsing en',
    'document parsing en',
    'document parsing cn',
    'table parsing en',
    'table parsing cn',
    'full-page OCR en',
    'full-page OCR cn',
}


def load_json(path: Path) -> Any:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def save_jsonl(path: Path, payloads: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for payload in payloads:
            handle.write(json.dumps(payload, ensure_ascii=False) + '\n')


def build_record_index(records: Iterable[dict[str, Any]], *, key_field: str) -> dict[int, dict[str, Any]]:
    index: dict[int, dict[str, Any]] = {}
    for record in records:
        key = record.get(key_field)
        if key is None:
            continue
        index[int(key)] = record
    return index


def resolve_qwen_score(record: dict[str, Any]) -> float:
    if record.get('rescored_score') is not None:
        return float(record['rescored_score'])
    return float(record['score'])


def infer_language(task_type: str) -> str:
    suffix = task_type.rsplit(' ', 1)[-1]
    if suffix in {'en', 'cn'}:
        return suffix
    raise ValueError(f'Unable to infer language from task type: {task_type}')


def collect_subset_targets() -> dict[str, tuple[str, int]]:
    targets: dict[str, tuple[str, int]] = {}
    for task_type, target in CORE_TYPE_TARGETS.items():
        targets[task_type] = ('core', target)
    for task_type, target in CONTROL_TYPE_TARGETS.items():
        targets[task_type] = ('control', target)
    return targets


def select_subset_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    targets = collect_subset_targets()

    for record in records:
        task_type = str(record['type'])
        if task_type in targets:
            grouped[task_type].append(record)

    selected: list[dict[str, Any]] = []
    for task_type, (subset_split, target_count) in targets.items():
        candidates = sorted(grouped.get(task_type, []), key=lambda row: (resolve_qwen_score(row), int(row['id'])))
        if len(candidates) < target_count:
            raise ValueError(
                f'Not enough candidates for {task_type}: expected {target_count}, found {len(candidates)}'
            )
        for rank, candidate in enumerate(candidates[:target_count], start=1):
            enriched = dict(candidate)
            enriched['subset_split'] = subset_split
            enriched['selection_rank_within_type'] = rank
            selected.append(enriched)

    return sorted(
        selected,
        key=lambda row: (
            0 if row['subset_split'] == 'core' else 1,
            str(row['type']),
            int(row['selection_rank_within_type']),
            int(row['id']),
        ),
    )


def build_manifest_rows(selected_records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in selected_records:
        task_type = str(record['type'])
        rows.append(
            {
                'sample_id': int(record['id']),
                'image_path': str(record['image_path']),
                'task_type': task_type,
                'bucket': TASK_TYPE_TO_BUCKET.get(task_type),
                'question': str(record['question']),
                'gold_answers': list(record['answers']),
                'qwen_pred': str(record['predict']),
                'qwen_score': resolve_qwen_score(record),
                'qwen_original_score': float(record['score']),
                'subset_split': str(record['subset_split']),
                'language': infer_language(task_type),
                'selection_rank_within_type': int(record['selection_rank_within_type']),
            }
        )
    return rows


def summarize_manifest_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    row_list = list(rows)
    per_task_type = Counter(str(row['task_type']) for row in row_list)
    subset_split_counts = Counter(str(row['subset_split']) for row in row_list)
    language_counts = Counter(str(row['language']) for row in row_list)

    return {
        'sample_count': len(row_list),
        'subset_split_counts': dict(subset_split_counts),
        'language_counts': dict(language_counts),
        'per_task_type_counts': dict(per_task_type),
        'per_task_type_target_counts': {**CORE_TYPE_TARGETS, **CONTROL_TYPE_TARGETS},
        'score_source': 'rescored_score',
        'average_qwen_score': sum(float(row['qwen_score']) for row in row_list) / len(row_list) if row_list else 0.0,
    }


def _has_boxes(support_boxes: list[list[int]] | None) -> bool:
    return bool(support_boxes)


def _has_text(text: str | None) -> bool:
    return bool((text or '').strip())


def _has_support_text(support_text: list[str] | None) -> bool:
    return any(str(item).strip() for item in (support_text or []))


def _oracle_non_whitespace_length(text: str | None) -> int:
    return len(''.join((text or '').split()))


def detect_route_conflict(*, task_type: str, support_text: list[str] | None, oracle_text: str | None) -> bool:
    if task_type not in PARSING_HEAVY_TASK_TYPES:
        return False
    return _has_support_text(support_text) and _oracle_non_whitespace_length(oracle_text) < 10


def classify_evidence_confidence(
    *,
    fused_present: bool,
    support_boxes: list[list[int]] | None,
    oracle_text: str | None,
    route_conflict: bool,
) -> str:
    if not fused_present or route_conflict:
        return 'low'
    has_boxes = _has_boxes(support_boxes)
    has_oracle = _has_text(oracle_text)
    if has_boxes and has_oracle:
        return 'high'
    if has_boxes or has_oracle:
        return 'medium'
    return 'low'


def collect_review_reasons(
    *,
    fused_present: bool,
    task_type: str,
    support_boxes: list[list[int]] | None,
    support_text: list[str] | None,
    oracle_text: str | None,
) -> list[str]:
    reasons: list[str] = []
    if not fused_present:
        reasons.append('missing_fused')
    if not _has_boxes(support_boxes):
        reasons.append('missing_boxes')
    if not _has_text(oracle_text):
        reasons.append('missing_oracle')
    if detect_route_conflict(task_type=task_type, support_text=support_text, oracle_text=oracle_text):
        reasons.append('route_conflict')
    if _has_support_text(support_text) and _oracle_non_whitespace_length(oracle_text) < 10:
        reasons.append('short_oracle')

    unique_reasons: list[str] = []
    for reason in reasons:
        if reason not in unique_reasons:
            unique_reasons.append(reason)
    return unique_reasons


def _derive_evidence_source(
    *,
    fused_record: dict[str, Any] | None,
    spotting_record: dict[str, Any] | None,
    parsing_record: dict[str, Any] | None,
) -> str:
    if fused_record and fused_record.get('evidence_source'):
        return str(fused_record['evidence_source'])
    if spotting_record and parsing_record:
        return 'fused'
    if spotting_record:
        return 'spotting'
    if parsing_record:
        return 'parsing'
    return 'missing'


def merge_subset_rows(
    *,
    subset_rows: Iterable[dict[str, Any]],
    fused_index: dict[int, dict[str, Any]],
    spotting_index: dict[int, dict[str, Any]],
    parsing_index: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    merged_rows: list[dict[str, Any]] = []

    for subset_row in subset_rows:
        sample_id = int(subset_row['sample_id'])
        fused_record = fused_index.get(sample_id)
        spotting_record = spotting_index.get(sample_id)
        parsing_record = parsing_index.get(sample_id)

        support_boxes = list((fused_record or {}).get('support_boxes') or (spotting_record or {}).get('support_boxes') or [])
        support_text = list((fused_record or {}).get('support_text') or (spotting_record or {}).get('support_text') or [])
        oracle_text = str((fused_record or {}).get('oracle_text') or (parsing_record or {}).get('oracle_text') or '')
        route_conflict = detect_route_conflict(
            task_type=str(subset_row['task_type']),
            support_text=support_text,
            oracle_text=oracle_text,
        )
        evidence_confidence = classify_evidence_confidence(
            fused_present=fused_record is not None,
            support_boxes=support_boxes,
            oracle_text=oracle_text,
            route_conflict=route_conflict,
        )
        review_reasons = collect_review_reasons(
            fused_present=fused_record is not None,
            task_type=str(subset_row['task_type']),
            support_boxes=support_boxes,
            support_text=support_text,
            oracle_text=oracle_text,
        )

        merged_rows.append(
            {
                **dict(subset_row),
                'hunyuan_spotting_raw': (spotting_record or {}).get('raw_output'),
                'hunyuan_spotting_boxes': list((spotting_record or {}).get('support_boxes') or []),
                'hunyuan_spotting_texts': list((spotting_record or {}).get('support_text') or []),
                'hunyuan_spotting_conf': None,
                'hunyuan_parsing_raw': (parsing_record or {}).get('raw_output'),
                'hunyuan_oracle_text': str((parsing_record or {}).get('oracle_text') or ''),
                'hunyuan_oracle_structured': (parsing_record or {}).get('oracle_structured'),
                'hunyuan_parsing_conf': None,
                'support_boxes': support_boxes,
                'support_text': support_text,
                'oracle_text': oracle_text,
                'evidence_source': _derive_evidence_source(
                    fused_record=fused_record,
                    spotting_record=spotting_record,
                    parsing_record=parsing_record,
                ),
                'evidence_confidence': evidence_confidence,
                'needs_human_review': evidence_confidence == 'low' or bool(review_reasons),
                'review_reason': '|'.join(review_reasons),
            }
        )

    return merged_rows


def extract_low_confidence_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows if row.get('evidence_confidence') == 'low']


def summarize_merged_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    row_list = list(rows)
    confidence_counts = Counter(str(row['evidence_confidence']) for row in row_list)
    subset_split_counts = Counter(str(row['subset_split']) for row in row_list)
    per_task_type_counts = Counter(str(row['task_type']) for row in row_list)
    review_reason_counts = Counter()
    any_evidence_count = 0

    for row in row_list:
        if _has_boxes(row.get('support_boxes')) or _has_text(row.get('oracle_text')):
            any_evidence_count += 1
        review_reason = str(row.get('review_reason') or '')
        for reason in review_reason.split('|'):
            if reason:
                review_reason_counts[reason] += 1

    total = len(row_list)
    ordered_confidence_counts = {
        'high': int(confidence_counts.get('high', 0)),
        'medium': int(confidence_counts.get('medium', 0)),
        'low': int(confidence_counts.get('low', 0)),
    }

    return {
        'sample_count': total,
        'subset_split_counts': dict(subset_split_counts),
        'per_task_type_counts': dict(per_task_type_counts),
        'evidence_coverage_rate': (any_evidence_count / total) if total else 0.0,
        'confidence_counts': ordered_confidence_counts,
        'confidence_ratios': {
            level: (count / total if total else 0.0)
            for level, count in ordered_confidence_counts.items()
        },
        'low_confidence_pool_size': ordered_confidence_counts['low'],
        'review_reason_counts': dict(review_reason_counts),
        'needs_human_review_count': sum(1 for row in row_list if bool(row.get('needs_human_review'))),
    }
