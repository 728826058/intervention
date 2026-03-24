# Milestone M2 — Conflict Review UI

## Goal
- 审核 `route_conflict` 样本
- 浏览当前活跃的全部 `1000` 条样本
- 如果 `HunyuanOCR` 明显不可信，直接剔除，并从全集同类型重抽一条补齐到 `1000`

## Structure
- `src/m2_review/`: 队列筛选、优先级、补样与摘要逻辑
- `scripts/run_m2_sync_review_queue.py`: 从 M1 产物初始化/刷新冲突审核队列
- `app.py`: 极简 Streamlit 审核页面
- `tests/test_m2_core.py`: 纯逻辑测试

## Queue sync
```bash
python intervention/2026-03-24_milestone_m2_review_queue_audit/scripts/run_m2_sync_review_queue.py --overwrite
```

## Launch UI
```bash
streamlit run intervention/2026-03-24_milestone_m2_review_queue_audit/app.py
```

## Current policy
- 只把 `review_reason` 含 `route_conflict` 的活跃样本放进队列
- 页面支持“冲突审核”与“全部样本浏览”两种模式
- `保留`：标记该冲突样本已人工确认并保留
- `剔除并补齐 1000`：将该样本设为 inactive，并从同 `task_type` 的全量候选中按既有排序规则抽下一条补位
- 不允许手工修框；Oracle 不可靠时只能剔除
