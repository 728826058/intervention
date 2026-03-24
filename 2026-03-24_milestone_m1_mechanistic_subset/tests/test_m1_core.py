from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path


MILESTONE_ROOT = Path(__file__).resolve().parents[1]
SRC = MILESTONE_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from m1_subset.core import (  # noqa: E402
    CONTROL_TYPE_TARGETS,
    CORE_TYPE_TARGETS,
    build_manifest_rows,
    classify_evidence_confidence,
    merge_subset_rows,
    select_subset_records,
    summarize_merged_rows,
)


def _make_baseline_record(*, sample_id: int, task_type: str, score: float) -> dict:
    return {
        'id': sample_id,
        'type': task_type,
        'question': f'question-{sample_id}',
        'answers': [f'answer-{sample_id}'],
        'predict': f'predict-{sample_id}',
        'score': score,
        'rescored_score': score,
        'image_path': f'hf://ling99/OCRBench_v2/test/{sample_id}',
    }


def test_select_subset_records_uses_exact_targets_and_lowest_scores_first() -> None:
    records: list[dict] = []
    next_sample_id = 0
    all_targets = dict(CORE_TYPE_TARGETS)
    all_targets.update(CONTROL_TYPE_TARGETS)

    for task_type, target in all_targets.items():
        for offset in range(target + 2):
            records.append(
                _make_baseline_record(
                    sample_id=next_sample_id,
                    task_type=task_type,
                    score=float(offset),
                )
            )
            next_sample_id += 1

    selected = select_subset_records(records)

    assert len(selected) == 1000
    assert len({record['id'] for record in selected}) == 1000

    split_counts = Counter(record['subset_split'] for record in selected)
    assert split_counts == {'core': 800, 'control': 200}

    per_type_counts = Counter(record['type'] for record in selected)
    assert per_type_counts == all_targets

    for task_type, target in all_targets.items():
        task_rows = [record for record in selected if record['type'] == task_type]
        assert [record['selection_rank_within_type'] for record in task_rows] == list(range(1, target + 1))
        assert [record['rescored_score'] for record in task_rows] == [float(value) for value in range(target)]


def test_merge_subset_rows_populates_evidence_and_review_fields() -> None:
    subset_rows = build_manifest_rows(
        [
            {
                'id': 10,
                'type': 'chart parsing en',
                'question': 'q-10',
                'answers': ['a-10'],
                'predict': 'p-10',
                'score': 0.1,
                'rescored_score': 0.1,
                'image_path': 'hf://ling99/OCRBench_v2/test/10',
                'subset_split': 'core',
                'selection_rank_within_type': 1,
            },
            {
                'id': 11,
                'type': 'reasoning VQA en',
                'question': 'q-11',
                'answers': ['a-11'],
                'predict': 'p-11',
                'score': 0.9,
                'rescored_score': 0.9,
                'image_path': 'hf://ling99/OCRBench_v2/test/11',
                'subset_split': 'control',
                'selection_rank_within_type': 1,
            },
        ]
    )
    fused_index = {
        10: {
            'sample_id': 10,
            'support_boxes': [[1, 2, 3, 4]],
            'support_text': ['cell value'],
            'oracle_text': 'short',
            'evidence_source': 'fused',
        },
        11: {
            'sample_id': 11,
            'support_boxes': [[5, 6, 7, 8]],
            'support_text': ['reasoning clue'],
            'oracle_text': 'oracle reasoning text',
            'evidence_source': 'fused',
        },
    }
    spotting_index = {
        10: {'sample_id': 10, 'raw_output': 'spot-10', 'support_boxes': [[1, 2, 3, 4]], 'support_text': ['cell value']},
        11: {'sample_id': 11, 'raw_output': 'spot-11', 'support_boxes': [[5, 6, 7, 8]], 'support_text': ['reasoning clue']},
    }
    parsing_index = {
        10: {'sample_id': 10, 'raw_output': 'parse-10', 'oracle_text': 'short', 'oracle_structured': None},
        11: {'sample_id': 11, 'raw_output': 'parse-11', 'oracle_text': 'oracle reasoning text', 'oracle_structured': None},
    }

    merged = merge_subset_rows(
        subset_rows=subset_rows,
        fused_index=fused_index,
        spotting_index=spotting_index,
        parsing_index=parsing_index,
    )

    low_row = next(row for row in merged if row['sample_id'] == 10)
    high_row = next(row for row in merged if row['sample_id'] == 11)

    assert low_row['hunyuan_spotting_raw'] == 'spot-10'
    assert low_row['hunyuan_parsing_raw'] == 'parse-10'
    assert low_row['support_boxes'] == [[1, 2, 3, 4]]
    assert low_row['oracle_text'] == 'short'
    assert low_row['evidence_confidence'] == 'low'
    assert low_row['needs_human_review'] is True
    assert low_row['review_reason'] == 'route_conflict|short_oracle'

    assert high_row['evidence_confidence'] == 'high'
    assert high_row['needs_human_review'] is False
    assert high_row['review_reason'] == ''


def test_classify_evidence_confidence_handles_presence_and_conflict() -> None:
    assert classify_evidence_confidence(fused_present=True, support_boxes=[[1, 1, 2, 2]], oracle_text='full text', route_conflict=False) == 'high'
    assert classify_evidence_confidence(fused_present=True, support_boxes=[], oracle_text='full text', route_conflict=False) == 'medium'
    assert classify_evidence_confidence(fused_present=True, support_boxes=[[1, 1, 2, 2]], oracle_text='', route_conflict=True) == 'low'
    assert classify_evidence_confidence(fused_present=False, support_boxes=[[1, 1, 2, 2]], oracle_text='full text', route_conflict=False) == 'low'


def test_summarize_merged_rows_reports_coverage_and_review_pool() -> None:
    rows = [
        {'sample_id': 1, 'task_type': 'chart parsing en', 'subset_split': 'core', 'evidence_confidence': 'high', 'needs_human_review': False, 'review_reason': '', 'support_boxes': [[1, 2, 3, 4]], 'oracle_text': 'abc'},
        {'sample_id': 2, 'task_type': 'chart parsing en', 'subset_split': 'core', 'evidence_confidence': 'medium', 'needs_human_review': False, 'review_reason': '', 'support_boxes': [], 'oracle_text': 'abc'},
        {'sample_id': 3, 'task_type': 'reasoning VQA en', 'subset_split': 'control', 'evidence_confidence': 'low', 'needs_human_review': True, 'review_reason': 'missing_fused', 'support_boxes': [], 'oracle_text': ''},
    ]

    summary = summarize_merged_rows(rows)

    assert summary['sample_count'] == 3
    assert summary['evidence_coverage_rate'] == 2 / 3
    assert summary['low_confidence_pool_size'] == 1
    assert summary['confidence_counts'] == {'high': 1, 'medium': 1, 'low': 1}
    assert summary['subset_split_counts'] == {'core': 2, 'control': 1}
    assert summary['review_reason_counts'] == {'missing_fused': 1}
