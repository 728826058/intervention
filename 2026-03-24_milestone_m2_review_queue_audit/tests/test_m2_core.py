from __future__ import annotations

import json
import sys
from pathlib import Path


MILESTONE_ROOT = Path(__file__).resolve().parents[1]
SRC = MILESTONE_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from m2_review.core import (  # noqa: E402
    build_browse_rows,
    choose_replacement_record,
    build_audit_user_prompt,
    build_review_queue_rows,
    merge_queue_and_audits,
    summarize_audit_results,
)


def _make_row(*, sample_id: int, confidence: str, review_reason: str, task_type: str = 'chart parsing en') -> dict:
    return {
        'sample_id': sample_id,
        'task_type': task_type,
        'question': f'q-{sample_id}',
        'gold_answers': [f'a-{sample_id}'],
        'qwen_pred': f'p-{sample_id}',
        'evidence_confidence': confidence,
        'needs_human_review': True,
        'review_reason': review_reason,
        'support_boxes': [[1, 2, 3, 4]],
        'support_text': ['box text'],
        'oracle_text': 'oracle text',
    }


def test_build_review_queue_rows_sorts_by_priority_and_assigns_ids() -> None:
    rows = [
        _make_row(sample_id=3, confidence='medium', review_reason='short_oracle'),
        _make_row(sample_id=1, confidence='low', review_reason='route_conflict|short_oracle', task_type='full-page OCR cn'),
        _make_row(sample_id=2, confidence='medium', review_reason='missing_boxes'),
    ]

    queue_rows = build_review_queue_rows(rows)

    assert [row['sample_id'] for row in queue_rows] == [1]
    assert [row['review_queue_id'] for row in queue_rows] == [1]
    assert queue_rows[0]['review_priority'] == 'p0_low_conflict'
    assert all(row['review_status'] == 'queued' for row in queue_rows)


def test_build_audit_user_prompt_contains_review_payload() -> None:
    queue_row = {
        'sample_id': 10,
        'task_type': 'full-page OCR cn',
        'question': 'Read all the text in the image.',
        'gold_answers': ['将軍鵝'],
        'qwen_pred': '将军鹅',
        'evidence_confidence': 'low',
        'review_reason': 'route_conflict|short_oracle',
        'support_boxes': [[205, 119, 703, 266]],
        'support_text': ['将軍鵝'],
        'oracle_text': '# 将軍鵝\n## 将軍鹅',
        'review_priority': 'p0_low_conflict',
    }

    prompt = build_audit_user_prompt(queue_row)
    payload = json.loads(prompt)

    assert payload['sample_id'] == 10
    assert payload['task_type'] == 'full-page OCR cn'
    assert payload['review_reason'] == ['route_conflict', 'short_oracle']
    assert payload['evidence']['support_boxes'] == [[205, 119, 703, 266]]
    assert payload['evidence']['oracle_text'] == '# 将軍鵝\n## 将軍鹅'


def test_merge_queue_and_audits_attaches_results() -> None:
    queue_rows = [
        {'review_queue_id': 1, 'sample_id': 10, 'review_status': 'queued'},
        {'review_queue_id': 2, 'sample_id': 11, 'review_status': 'queued'},
    ]
    audits = [
        {
            'sample_id': 10,
            'audit_result': {
                'review_verdict': 'accept',
                'needs_followup': False,
                'recommended_evidence_confidence': 'medium',
            },
        }
    ]

    merged = merge_queue_and_audits(queue_rows, audits)

    assert merged[0]['audit_result']['review_verdict'] == 'accept'
    assert merged[0]['review_status'] == 'audited'
    assert merged[1]['audit_result'] is None
    assert merged[1]['review_status'] == 'queued'


def test_summarize_audit_results_counts_verdicts_and_followups() -> None:
    audited_rows = [
        {'sample_id': 1, 'audit_result': {'review_verdict': 'accept', 'needs_followup': False, 'recommended_evidence_confidence': 'medium'}},
        {'sample_id': 2, 'audit_result': {'review_verdict': 'ambiguous', 'needs_followup': True, 'recommended_evidence_confidence': 'low'}},
        {'sample_id': 3, 'audit_result': None},
    ]

    summary = summarize_audit_results(audited_rows)

    assert summary['queue_count'] == 3
    assert summary['audited_count'] == 2
    assert summary['pending_count'] == 1
    assert summary['verdict_counts'] == {'accept': 1, 'ambiguous': 1}
    assert summary['followup_count'] == 1
    assert summary['recommended_confidence_counts'] == {'medium': 1, 'low': 1}


def test_choose_replacement_record_keeps_same_task_type_and_skips_active_or_excluded() -> None:
    candidates = [
        {'sample_id': 100, 'task_type': 'full-page OCR cn', 'qwen_score': 0.0},
        {'sample_id': 101, 'task_type': 'full-page OCR cn', 'qwen_score': 0.0},
        {'sample_id': 102, 'task_type': 'full-page OCR cn', 'qwen_score': 0.1},
        {'sample_id': 103, 'task_type': 'chart parsing en', 'qwen_score': 0.0},
    ]

    replacement = choose_replacement_record(
        task_type='full-page OCR cn',
        all_candidates=candidates,
        active_sample_ids={100, 101},
        excluded_sample_ids={102},
    )

    assert replacement is None

    replacement = choose_replacement_record(
        task_type='full-page OCR cn',
        all_candidates=candidates,
        active_sample_ids={100},
        excluded_sample_ids=set(),
    )

    assert replacement is not None
    assert replacement['sample_id'] == 101


def test_build_browse_rows_returns_active_rows_and_applies_filters() -> None:
    rows = [
        {
            'sample_id': 3,
            'task_type': 'chart parsing en',
            'subset_split': 'core',
            'manual_review_status': 'not_in_queue',
            'is_active': True,
            'source_row_kind': 'original',
        },
        {
            'sample_id': 1,
            'task_type': 'full-page OCR cn',
            'subset_split': 'core',
            'manual_review_status': 'kept',
            'is_active': True,
            'source_row_kind': 'original',
        },
        {
            'sample_id': 2,
            'task_type': 'full-page OCR cn',
            'subset_split': 'core',
            'manual_review_status': 'excluded',
            'is_active': False,
            'source_row_kind': 'original',
        },
        {
            'sample_id': 4,
            'task_type': 'full-page OCR cn',
            'subset_split': 'core',
            'manual_review_status': 'not_in_queue',
            'is_active': True,
            'source_row_kind': 'replacement',
        },
    ]

    browsable = build_browse_rows(rows)
    assert [row['sample_id'] for row in browsable] == [1, 3, 4]

    kept_only = build_browse_rows(rows, manual_review_status='kept')
    assert [row['sample_id'] for row in kept_only] == [1]

    task_filtered = build_browse_rows(rows, task_type='full-page OCR cn')
    assert [row['sample_id'] for row in task_filtered] == [1, 4]

    replacement_only = build_browse_rows(rows, source_row_kind='replacement')
    assert [row['sample_id'] for row in replacement_only] == [4]
