from __future__ import annotations

import copy
import sys
from pathlib import Path

from PIL import Image, ImageDraw

try:
    import streamlit as st
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        'streamlit 未安装。请先执行: python -m pip install streamlit'
    ) from exc


MILESTONE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = MILESTONE_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

M1_SRC = REPO_ROOT / 'intervention' / '2026-03-24_milestone_m1_mechanistic_subset' / 'src'
if str(M1_SRC) not in sys.path:
    sys.path.insert(0, str(M1_SRC))

from datasets import load_dataset  # noqa: E402
from m1_subset.core import build_manifest_rows, build_record_index, load_json, load_jsonl as load_jsonl_m1, merge_subset_rows  # noqa: E402
from m2_review.core import (  # noqa: E402
    bootstrap_curated_rows,
    build_browse_rows,
    build_review_queue_rows,
    choose_replacement_record,
    load_jsonl,
    save_json,
    save_jsonl,
    split_review_reasons,
    summarize_queue_rows,
)


OUTPUT_DIR = MILESTONE_ROOT / 'outputs' / 'conflict_review_2026-03-24'
CURATED_PATH = OUTPUT_DIR / 'curated_subset_with_evidence.jsonl'
QUEUE_PATH = OUTPUT_DIR / 'pending_conflict_queue.jsonl'
SUMMARY_PATH = OUTPUT_DIR / 'pending_conflict_summary.json'
M1_MERGED_PATH = (
    REPO_ROOT
    / 'intervention'
    / '2026-03-24_milestone_m1_mechanistic_subset'
    / 'outputs'
    / 'm1_subset_2026-03-24'
    / 'subset_with_evidence.jsonl'
)
BASELINE_PATH = REPO_ROOT / 'OCRBench_v2' / 'res_folder' / 'qwen3_vl_8b_instruct_rescored.json'
H0_ROOT = (
    REPO_ROOT
    / 'intervention'
    / '2026-03-24_milestone_h0_hunyuanocr_sidecar'
    / 'outputs'
    / 'vllm_client_only_2026-03-24'
)
DATASET_PATH = Path(
    '/home/sunlx24/dir_dev/huggingface_cache/hub/'
    'datasets--ling99--OCRBench_v2/snapshots/c7e7cdf23bdb6774661e9b0caf0d9935a42feb8b'
)


@st.cache_resource(show_spinner=False)
def get_dataset():
    return load_dataset(str(DATASET_PATH), split='test')


@st.cache_data(show_spinner=False)
def get_baseline_candidates() -> list[dict]:
    raw_records = load_json(BASELINE_PATH)
    grouped: dict[str, list[dict]] = {}
    for record in raw_records:
        task_type = str(record['type'])
        grouped.setdefault(task_type, []).append(record)

    candidates: list[dict] = []
    for task_type, records in grouped.items():
        ordered = sorted(records, key=lambda row: (float(row.get('rescored_score', row.get('score', 0.0))), int(row['id'])))
        for rank, record in enumerate(ordered, start=1):
            candidates.append(
                {
                    **dict(record),
                    'sample_id': int(record['id']),
                    'task_type': task_type,
                    'qwen_score': float(record.get('rescored_score', record.get('score', 0.0))),
                    'selection_rank_within_type': rank,
                }
            )
    return candidates


@st.cache_resource(show_spinner=False)
def get_h0_indexes() -> tuple[dict[int, dict], dict[int, dict], dict[int, dict]]:
    fused = build_record_index(load_jsonl_m1(H0_ROOT / 'fused' / 'h003_fused_00000_09999.jsonl'), key_field='sample_id')
    spotting = build_record_index(load_jsonl_m1(H0_ROOT / 'spotting' / 'h001_spotting_00000_09999.jsonl'), key_field='sample_id')
    parsing = build_record_index(load_jsonl_m1(H0_ROOT / 'parsing' / 'h002_parsing_00000_09999.jsonl'), key_field='sample_id')
    return fused, spotting, parsing


def ensure_workspace() -> list[dict]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if CURATED_PATH.exists():
        curated_rows = load_jsonl(CURATED_PATH)
    else:
        curated_rows = bootstrap_curated_rows(load_jsonl(M1_MERGED_PATH))
        save_jsonl(CURATED_PATH, curated_rows)
    sync_queue(curated_rows)
    return curated_rows


def sync_queue(curated_rows: list[dict]) -> list[dict]:
    queue_rows = build_review_queue_rows(curated_rows)
    save_jsonl(QUEUE_PATH, queue_rows)
    save_json(SUMMARY_PATH, summarize_queue_rows(queue_rows))
    return queue_rows


def save_curated(curated_rows: list[dict]) -> list[dict]:
    save_jsonl(CURATED_PATH, curated_rows)
    return sync_queue(curated_rows)


def draw_overlay(image: Image.Image, support_boxes: list[list[int]]) -> Image.Image:
    canvas = image.copy().convert('RGB')
    drawer = ImageDraw.Draw(canvas)
    for box in support_boxes or []:
        if len(box) != 4:
            continue
        drawer.rectangle(box, outline='red', width=4)
    return canvas


def materialize_replacement_row(candidate: dict, subset_split: str) -> dict:
    fused_index, spotting_index, parsing_index = get_h0_indexes()
    manifest_rows = build_manifest_rows(
        [
            {
                'id': int(candidate['sample_id']),
                'type': str(candidate['task_type']),
                'question': str(candidate['question']),
                'answers': list(candidate['answers']),
                'predict': str(candidate['predict']),
                'score': float(candidate.get('score', 0.0)),
                'rescored_score': float(candidate.get('rescored_score', candidate.get('qwen_score', 0.0))),
                'image_path': str(candidate['image_path']),
                'subset_split': subset_split,
                'selection_rank_within_type': int(candidate['selection_rank_within_type']),
            }
        ]
    )
    merged = merge_subset_rows(
        subset_rows=manifest_rows,
        fused_index=fused_index,
        spotting_index=spotting_index,
        parsing_index=parsing_index,
    )
    replacement = dict(merged[0])
    replacement['is_active'] = True
    replacement['source_row_kind'] = 'replacement'
    replacement['replacement_for_sample_id'] = None
    replacement['manual_review_status'] = 'pending' if 'route_conflict' in split_review_reasons(replacement.get('review_reason')) else 'not_in_queue'
    replacement['manual_review_note'] = ''
    return replacement


def keep_row(curated_rows: list[dict], sample_id: int) -> list[dict]:
    updated = copy.deepcopy(curated_rows)
    for row in updated:
        if int(row['sample_id']) == sample_id and bool(row.get('is_active', True)):
            row['manual_review_status'] = 'kept'
            row['manual_review_note'] = '保留：人工确认 Hunyuan 结果可接受，不剔除。'
            row['needs_human_review'] = False
            break
    save_curated(updated)
    return updated


def exclude_and_replace(curated_rows: list[dict], sample_id: int) -> list[dict]:
    updated = copy.deepcopy(curated_rows)
    target_row = None
    for row in updated:
        if int(row['sample_id']) == sample_id and bool(row.get('is_active', True)):
            target_row = row
            break
    if target_row is None:
        raise ValueError(f'Cannot find active row for sample_id={sample_id}')

    active_sample_ids = {int(row['sample_id']) for row in updated if bool(row.get('is_active', True))}
    excluded_sample_ids = {int(row['sample_id']) for row in updated if str(row.get('manual_review_status')) == 'excluded'}
    excluded_sample_ids.add(sample_id)
    replacement_candidate = choose_replacement_record(
        task_type=str(target_row['task_type']),
        all_candidates=get_baseline_candidates(),
        active_sample_ids=active_sample_ids,
        excluded_sample_ids=excluded_sample_ids,
    )
    if replacement_candidate is None:
        raise RuntimeError(f'No replacement candidate left for task_type={target_row["task_type"]}')

    target_row['is_active'] = False
    target_row['manual_review_status'] = 'excluded'
    target_row['manual_review_note'] = '剔除：Hunyuan 结果不可信，按纪律重抽同类型样本补齐。'
    target_row['needs_human_review'] = False

    replacement_row = materialize_replacement_row(replacement_candidate, subset_split=str(target_row['subset_split']))
    replacement_row['replacement_for_sample_id'] = sample_id
    updated.append(replacement_row)
    save_curated(updated)
    return updated


def render_sample(queue_row: dict) -> None:
    dataset = get_dataset()
    sample = dataset[int(queue_row['sample_id'])]
    original_image = sample['image']
    overlay_image = draw_overlay(original_image, queue_row.get('support_boxes') or [])

    st.subheader(f"sample_id={queue_row['sample_id']} · {queue_row['task_type']}")
    col_left, col_right = st.columns(2)
    with col_left:
        st.caption('原图')
        st.image(original_image, use_container_width=True)
    with col_right:
        st.caption('Hunyuan 结果（叠框 + 文本）')
        st.image(overlay_image, use_container_width=True)
        st.code('\n'.join([
            f"review_reason: {queue_row.get('review_reason', '')}",
            f"support_text: {queue_row.get('support_text', [])}",
            '--- oracle_text ---',
            str(queue_row.get('oracle_text', '')),
        ]), language='text')

    st.markdown('### 任务上下文')
    st.write({'question': queue_row['question'], 'gold_answers': queue_row['gold_answers'], 'qwen_pred': queue_row['qwen_pred']})
    st.warning('底线纪律：如果 Hunyuan 在胡说八道，绝对不要手工修框；直接剔除并补齐。')


def render_browse_sidebar(curated_rows: list[dict]) -> tuple[list[dict], dict[str, object]]:
    active_rows = build_browse_rows(curated_rows)
    task_types = sorted({str(row['task_type']) for row in active_rows})
    subset_splits = ['全部'] + sorted({str(row['subset_split']) for row in active_rows})
    manual_statuses = ['全部'] + sorted({str(row.get('manual_review_status', '')) for row in active_rows})
    source_kinds = ['全部'] + sorted({str(row.get('source_row_kind', 'original')) for row in active_rows})

    selected_task_type = st.sidebar.selectbox('任务类型', ['全部'] + task_types)
    selected_subset_split = st.sidebar.selectbox('子集分组', subset_splits)
    selected_manual_status = st.sidebar.selectbox('审核状态', manual_statuses)
    selected_source_kind = st.sidebar.selectbox('样本来源', source_kinds)
    selected_sample_id = st.sidebar.number_input('跳转到 sample_id（0 表示不限制）', min_value=0, value=0, step=1)

    browsable_rows = build_browse_rows(
        curated_rows,
        task_type=None if selected_task_type == '全部' else selected_task_type,
        subset_split=None if selected_subset_split == '全部' else selected_subset_split,
        manual_review_status=None if selected_manual_status == '全部' else selected_manual_status,
        source_row_kind=None if selected_source_kind == '全部' else selected_source_kind,
    )
    if selected_sample_id:
        browsable_rows = [row for row in browsable_rows if int(row['sample_id']) == int(selected_sample_id)]

    browse_meta = {
        'active_count': len(active_rows),
        'filtered_count': len(browsable_rows),
        'task_types': len(task_types),
    }
    return browsable_rows, browse_meta


def main() -> None:
    st.set_page_config(page_title='M2 Conflict Review', layout='wide')
    st.title('M2 冲突样本审核台')
    st.caption('支持两种模式：冲突审核 / 全部 1000 条浏览。左边原图，右边 Hunyuan 结果。')

    curated_rows = ensure_workspace()
    queue_rows = build_review_queue_rows(curated_rows)
    summary = summarize_queue_rows(queue_rows)
    browse_mode = st.sidebar.radio('页面模式', ['冲突审核', '全部样本浏览'], index=0)
    st.sidebar.metric('待审冲突样本', summary['queue_count'])
    st.sidebar.json(summary)

    if browse_mode == '全部样本浏览':
        browsable_rows, browse_meta = render_browse_sidebar(curated_rows)
        st.sidebar.metric('活跃样本总数', int(browse_meta['active_count']))
        st.sidebar.metric('当前过滤后样本数', int(browse_meta['filtered_count']))

        if not browsable_rows:
            st.warning('当前过滤条件下没有样本。')
            return

        browse_ids = [row['sample_id'] for row in browsable_rows]
        selected_sample_id = st.sidebar.selectbox('选择 sample', browse_ids, format_func=lambda value: f'sample_id={value}')
        current_row = next(row for row in browsable_rows if int(row['sample_id']) == int(selected_sample_id))

        st.info(
            f"当前浏览 {len(browsable_rows)} / {browse_meta['active_count']} 条活跃样本；"
            f"状态={current_row.get('manual_review_status')}，来源={current_row.get('source_row_kind')}"
        )
        render_sample(current_row)
        return

    if not queue_rows:
        st.success('当前没有待审的冲突样本。你可以切到“全部样本浏览”查看 1000 条样本。')
        browsable_rows, browse_meta = render_browse_sidebar(curated_rows)
        st.sidebar.metric('活跃样本总数', int(browse_meta['active_count']))
        st.sidebar.metric('当前过滤后样本数', int(browse_meta['filtered_count']))
        if browsable_rows:
            selected_sample_id = st.sidebar.selectbox('选择 sample', [row['sample_id'] for row in browsable_rows], format_func=lambda value: f'sample_id={value}')
            current_row = next(row for row in browsable_rows if int(row['sample_id']) == int(selected_sample_id))
            render_sample(current_row)
        return

    queue_ids = [row['review_queue_id'] for row in queue_rows]
    selected_queue_id = st.sidebar.selectbox('选择样本', queue_ids, format_func=lambda value: f'Queue #{value}')
    current_row = next(row for row in queue_rows if row['review_queue_id'] == selected_queue_id)

    render_sample(current_row)

    col_keep, col_exclude = st.columns(2)
    with col_keep:
        if st.button('保留', type='primary', use_container_width=True):
            keep_row(curated_rows, int(current_row['sample_id']))
            st.rerun()
    with col_exclude:
        if st.button('剔除并补齐 1000', use_container_width=True):
            exclude_and_replace(curated_rows, int(current_row['sample_id']))
            st.rerun()


if __name__ == '__main__':
    main()
