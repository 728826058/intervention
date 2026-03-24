from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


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


def split_review_reasons(review_reason: str | None) -> list[str]:
    return [item for item in str(review_reason or '').split('|') if item]


def bootstrap_curated_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    curated_rows: list[dict[str, Any]] = []
    for row in rows:
        reasons = split_review_reasons(row.get('review_reason'))
        curated_rows.append(
            {
                **dict(row),
                'is_active': True,
                'source_row_kind': 'original',
                'replacement_for_sample_id': None,
                'manual_review_status': 'pending' if 'route_conflict' in reasons else 'not_in_queue',
                'manual_review_note': '',
            }
        )
    return curated_rows


def classify_review_priority(row: dict[str, Any]) -> tuple[int, str]:
    reasons = set(split_review_reasons(row.get('review_reason')))
    confidence = str(row.get('evidence_confidence', ''))
    if confidence == 'low' or 'route_conflict' in reasons:
        return (0, 'p0_low_conflict')
    if 'missing_boxes' in reasons:
        return (1, 'p1_missing_boxes')
    if 'short_oracle' in reasons:
        return (2, 'p2_short_oracle')
    if 'missing_oracle' in reasons:
        return (3, 'p3_missing_oracle')
    return (4, 'p4_other_review')


def build_review_queue_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    queued: list[dict[str, Any]] = []
    for row in rows:
        if not bool(row.get('is_active', True)):
            continue
        reasons = set(split_review_reasons(row.get('review_reason')))
        manual_status = str(row.get('manual_review_status', 'pending'))
        if 'route_conflict' not in reasons or manual_status != 'pending':
            continue
        priority_rank, priority_label = classify_review_priority(row)
        queued.append(
            {
                **dict(row),
                'review_priority_rank': priority_rank,
                'review_priority': priority_label,
                'review_status': 'queued',
            }
        )

    queued.sort(key=lambda row: (int(row['review_priority_rank']), int(row['sample_id'])))
    for queue_id, row in enumerate(queued, start=1):
        row['review_queue_id'] = queue_id
    return queued


def summarize_queue_rows(queue_rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(queue_rows)
    priority_counts = Counter(str(row['review_priority']) for row in rows)
    task_type_counts = Counter(str(row['task_type']) for row in rows)
    reason_counts = Counter()
    for row in rows:
        for reason in split_review_reasons(row.get('review_reason')):
            reason_counts[reason] += 1

    return {
        'queue_count': len(rows),
        'priority_counts': dict(priority_counts),
        'task_type_counts': dict(task_type_counts),
        'reason_counts': dict(reason_counts),
    }


def build_browse_rows(
    rows: Iterable[dict[str, Any]],
    *,
    task_type: str | None = None,
    subset_split: str | None = None,
    manual_review_status: str | None = None,
    source_row_kind: str | None = None,
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if not bool(row.get('is_active', True)):
            continue
        if task_type and str(row.get('task_type')) != task_type:
            continue
        if subset_split and str(row.get('subset_split')) != subset_split:
            continue
        if manual_review_status and str(row.get('manual_review_status')) != manual_review_status:
            continue
        if source_row_kind and str(row.get('source_row_kind')) != source_row_kind:
            continue
        filtered.append(dict(row))
    return sorted(filtered, key=lambda row: int(row['sample_id']))


def build_audit_user_prompt(queue_row: dict[str, Any]) -> str:
    payload = {
        'sample_id': queue_row.get('sample_id'),
        'task_type': queue_row.get('task_type'),
        'question': queue_row.get('question'),
        'gold_answers': queue_row.get('gold_answers', []),
        'qwen_pred': queue_row.get('qwen_pred'),
        'review_priority': queue_row.get('review_priority'),
        'review_reason': split_review_reasons(queue_row.get('review_reason')),
        'evidence_confidence': queue_row.get('evidence_confidence'),
        'evidence': {
            'support_boxes': queue_row.get('support_boxes', []),
            'support_text': queue_row.get('support_text', []),
            'oracle_text': queue_row.get('oracle_text', ''),
        },
        'instruction': {
            'goal': '检查 Hunyuan 证据是否可靠；如果明显胡说八道，应建议剔除而不是手工修框。',
            'strict_rule': 'Oracle 必须绝对正确；模糊废图或不可信 OCR 一律建议剔除。',
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def choose_replacement_record(
    *,
    task_type: str,
    all_candidates: Iterable[dict[str, Any]],
    active_sample_ids: set[int],
    excluded_sample_ids: set[int],
) -> dict[str, Any] | None:
    filtered = [row for row in all_candidates if str(row.get('task_type') or row.get('type')) == task_type]
    filtered.sort(
        key=lambda row: (
            float(row.get('qwen_score', row.get('rescored_score', row.get('score', 0.0)))),
            int(row.get('sample_id', row.get('id'))),
        )
    )
    for row in filtered:
        sample_id = int(row.get('sample_id', row.get('id')))
        if sample_id in active_sample_ids or sample_id in excluded_sample_ids:
            continue
        return dict(row)
    return None


def merge_queue_and_audits(queue_rows: Iterable[dict[str, Any]], audits: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    audit_index = {int(item['sample_id']): item for item in audits}
    merged_rows: list[dict[str, Any]] = []
    for row in queue_rows:
        sample_id = int(row['sample_id'])
        audit_record = audit_index.get(sample_id)
        merged_rows.append(
            {
                **dict(row),
                'audit_result': None if audit_record is None else audit_record.get('audit_result'),
                'review_status': 'queued' if audit_record is None else 'audited',
            }
        )
    return merged_rows


def summarize_audit_results(audited_rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(audited_rows)
    verdict_counts = Counter()
    recommended_confidence_counts = Counter()
    followup_count = 0
    audited_count = 0
    for row in rows:
        audit_result = row.get('audit_result')
        if not audit_result:
            continue
        audited_count += 1
        verdict = str(audit_result.get('review_verdict'))
        if verdict:
            verdict_counts[verdict] += 1
        confidence = str(audit_result.get('recommended_evidence_confidence'))
        if confidence:
            recommended_confidence_counts[confidence] += 1
        if bool(audit_result.get('needs_followup')):
            followup_count += 1

    return {
        'queue_count': len(rows),
        'audited_count': audited_count,
        'pending_count': len(rows) - audited_count,
        'verdict_counts': dict(verdict_counts),
        'recommended_confidence_counts': dict(recommended_confidence_counts),
        'followup_count': followup_count,
    }
