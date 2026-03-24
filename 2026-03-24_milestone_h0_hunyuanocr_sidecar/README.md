# Milestone H0 — HunyuanOCR Sidecar Smoke

## Structure
- `src/h0_sidecar/`: H0 reusable Python helpers
- `tests/`: pure-logic pytest coverage for path resolution, spotting parsing, and fusion rules
- `outputs/smoke_2026-03-24/`: real smoke-run artifacts
- `review/`: implementer self-review and follow-up review notes
- `scripts/run_h0_smoke.py`: end-to-end smoke entrypoint

## External run command
```bash
conda run --no-capture-output -n hulla python intervention/2026-03-24_milestone_h0_hunyuanocr_sidecar/scripts/run_h0_smoke.py
```

## What H0 covers
1. compatibility / load smoke
2. spotting artifact generation
3. parsing artifact generation
4. fused artifact generation
5. spotting coordinate denormalization + visualization via `HunyuanOCR/Hunyuan-OCR-master/utils.py`


## Full-run commands
```bash
# single shard
conda run --no-capture-output -n hulla python intervention/2026-03-24_milestone_h0_hunyuanocr_sidecar/scripts/run_h0_batch.py --route spotting --start-index 0 --end-index 100 --device cuda:0 --max-new-tokens 8192 --output-jsonl intervention/2026-03-24_milestone_h0_hunyuanocr_sidecar/outputs/full_run_2026-03-24/spotting/demo.jsonl

# dual-GPU full run launcher
bash intervention/2026-03-24_milestone_h0_hunyuanocr_sidecar/scripts/launch_h0_full_dual_gpu.sh
```


## One-shot full run
```bash
bash intervention/2026-03-24_milestone_h0_hunyuanocr_sidecar/scripts/run_h0_full_all.sh
```

Optional overrides:
```bash
GPU_PAIR=0,1 INPUT_DEVICE=cuda:0 SPOT_TOKENS=16384 PARSE_TOKENS=32768 bash intervention/2026-03-24_milestone_h0_hunyuanocr_sidecar/scripts/run_h0_full_all.sh
```

Model-parallel full runs use `CUDA_VISIBLE_DEVICES=${GPU_PAIR}` and `--device-map auto` to shard one model instance across two GPUs.


## Independent dual-vLLM launch
```bash
bash intervention/2026-03-24_milestone_h0_hunyuanocr_sidecar/scripts/start_hunyuanocr_vllm_dual_independent.sh
```

This starts two separate servers:
- GPU0 -> `http://127.0.0.1:8000/v1`
- GPU1 -> `http://127.0.0.1:8001/v1`

Optional overrides:
```bash
GPU0=0 GPU1=1 PORT0=8000 PORT1=8001 MAX_MODEL_LEN=32768 bash intervention/2026-03-24_milestone_h0_hunyuanocr_sidecar/scripts/start_hunyuanocr_vllm_dual_independent.sh
```
