#!/usr/bin/env bash
set -Eeuo pipefail

trap 'echo "[ERROR] ${BASH_SOURCE[0]}:${LINENO}: ${BASH_COMMAND}" >&2' ERR

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
MILESTONE_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
REPO_ROOT="$(cd -- "${MILESTONE_ROOT}/../.." && pwd -P)"

# Service behavior
START_SERVERS="${START_SERVERS:-0}"
START_DELAY_SECONDS="${START_DELAY_SECONDS:-5}"
GPU0="${GPU0:-0}"
GPU1="${GPU1:-1}"
HOST="${HOST:-127.0.0.1}"
PORT_SPOT="${PORT_SPOT:-8000}"
PORT_PARSE="${PORT_PARSE:-8001}"
BASE_URL_SPOT="${BASE_URL_SPOT:-http://${HOST}:${PORT_SPOT}/v1}"
BASE_URL_PARSE="${BASE_URL_PARSE:-http://${HOST}:${PORT_PARSE}/v1}"
MODEL_DIR="${MODEL_DIR:-${REPO_ROOT}/HunyuanOCR/HunyuanOCR_model}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-tencent/HunyuanOCR}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"

# Inference behavior
SPOT_TOKENS="${SPOT_TOKENS:-16384}"
PARSE_TOKENS="${PARSE_TOKENS:-16384}"
CACHE_DIR="${CACHE_DIR:-${MILESTONE_ROOT}/.cache/datasets}"
RUN_ROOT="${RUN_ROOT:-${MILESTONE_ROOT}/outputs/vllm_client_only_2026-03-24}"
COMPAT_DIR="${RUN_ROOT}/compatibility"
SPOT_DIR="${RUN_ROOT}/spotting"
PARSE_DIR="${RUN_ROOT}/parsing"
FUSED_DIR="${RUN_ROOT}/fused"
LOG_DIR="${RUN_ROOT}/logs"
SERVER_LOG_DIR="${RUN_ROOT}/server_logs"
PID0_FILE="${SERVER_LOG_DIR}/vllm_gpu${GPU0}_port${PORT_SPOT}.pid"
PID1_FILE="${SERVER_LOG_DIR}/vllm_gpu${GPU1}_port${PORT_PARSE}.pid"

mkdir -p "${CACHE_DIR}" "${COMPAT_DIR}" "${SPOT_DIR}" "${PARSE_DIR}" "${FUSED_DIR}" "${LOG_DIR}" "${SERVER_LOG_DIR}"

wait_for_server() {
  local url="$1"
  local name="$2"
  local tries=60
  local delay=5
  for ((i=1; i<=tries; i++)); do
    if curl -fsS "${url}/models" >/dev/null 2>&1; then
      echo "[INFO] ${name} ready: ${url}"
      return 0
    fi
    sleep "$delay"
  done
  echo "[ERROR] ${name} not ready: ${url}" >&2
  return 1
}

start_server() {
  local gpu_id="$1"
  local port="$2"
  local pid_file="$3"
  local log_file="${SERVER_LOG_DIR}/vllm_gpu${gpu_id}_port${port}.log"

  if [[ -f "$pid_file" ]]; then
    local old_pid
    old_pid="$(cat "$pid_file")"
    if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
      echo "[ERROR] Existing server PID ${old_pid} from ${pid_file} is still running." >&2
      exit 1
    fi
  fi

  nohup bash -lc '
    set -Eeuo pipefail
    export CUDA_VISIBLE_DEVICES="'"${gpu_id}"'"
    conda run --no-capture-output -n hulla vllm serve "'"${MODEL_DIR}"'" \
      --host "'"${HOST}"'" \
      --port "'"${port}"'" \
      --served-model-name "'"${SERVED_MODEL_NAME}"'" \
      --trust-remote-code \
      --no-enable-prefix-caching \
      --mm-processor-cache-gb 0
  ' > "$log_file" 2>&1 &
  local pid=$!
  echo "$pid" > "$pid_file"
  echo "[INFO] Started server gpu=${gpu_id} port=${port} pid=${pid} log=${log_file}"
}

run_h0_client() {
  local mode="$1"
  local base_url="$2"
  local output_path="$3"
  local max_new_tokens="$4"
  local log_file="$5"

  MODE="$mode" \
  BASE_URL="$base_url" \
  OUTPUT_PATH="$output_path" \
  MAX_NEW_TOKENS="$max_new_tokens" \
  REPO_ROOT="$REPO_ROOT" \
  CACHE_DIR="$CACHE_DIR" \
  SERVED_MODEL_NAME="$SERVED_MODEL_NAME" \
  conda run --no-capture-output -n hull python - <<'PY' > "$log_file" 2>&1
from __future__ import annotations
import base64
import io
import json
import os
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI

import sys
repo_root = Path(os.environ['REPO_ROOT']).resolve()
src = repo_root / 'intervention' / '2026-03-24_milestone_h0_hunyuanocr_sidecar' / 'src'
if str(src) not in sys.path:
    sys.path.insert(0, str(src))

from h0_sidecar.core import (  # type: ignore
    SPOTTING_PROMPT,
    PARSING_PROMPT,
    append_jsonl,
    build_parsing_artifact,
    build_spotting_artifact,
    import_hyocr_utils,
    load_processed_sample_ids,
    resolve_paths,
)

mode = os.environ['MODE']
base_url = os.environ['BASE_URL']
output_path = Path(os.environ['OUTPUT_PATH']).resolve()
max_new_tokens = int(os.environ['MAX_NEW_TOKENS'])
cache_dir = Path(os.environ['CACHE_DIR']).resolve()
served_model_name = os.environ['SERVED_MODEL_NAME']
cache_dir.mkdir(parents=True, exist_ok=True)

paths = resolve_paths(repo_root)
hy_utils = import_hyocr_utils(paths.utils_path)
dataset = load_dataset(str(paths.dataset_path), split='test', cache_dir=str(cache_dir))
processed = load_processed_sample_ids(output_path)
client = OpenAI(api_key='EMPTY', base_url=base_url, timeout=3600)

def encode_pil_image(image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

for sample_id in range(len(dataset)):
    if sample_id in processed:
        continue
    sample = dataset[sample_id]
    if mode == 'compatibility' and sample_id != 8600:
        continue
    if mode == 'spotting':
        prompt = SPOTTING_PROMPT
    elif mode == 'parsing':
        prompt = PARSING_PROMPT
    else:
        prompt = sample['question']

    response = client.chat.completions.create(
        model=served_model_name,
        messages=[
            {
                'role': 'user',
                'content': [
                    {
                        'type': 'image_url',
                        'image_url': {'url': f"data:image/png;base64,{encode_pil_image(sample['image'])}"},
                    },
                    {'type': 'text', 'text': prompt},
                ],
            }
        ],
        temperature=0.0,
        top_p=0.95,
        stream=False,
        max_tokens=max_new_tokens,
        extra_body={'top_k': 1, 'repetition_penalty': 1.2},
    )
    raw_output = response.choices[0].message.content or ''

    if mode == 'compatibility':
        payload = {
            'sample_id': sample_id,
            'task_type': sample['type'],
            'question': sample['question'],
            'gold_answers': sample['answers'],
            'route': 'compatibility',
            'prediction': raw_output,
            'base_url': base_url,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        break
    elif mode == 'spotting':
        payload = build_spotting_artifact(sample_id=sample_id, sample=sample, raw_output=raw_output, utils_module=hy_utils)
        append_jsonl(output_path, payload)
    elif mode == 'parsing':
        payload = build_parsing_artifact(sample_id=sample_id, sample=sample, raw_output=raw_output, utils_module=hy_utils)
        append_jsonl(output_path, payload)
    else:
        raise ValueError(f'unsupported mode: {mode}')
PY
}

run_fusion() {
  SPOT_JSONL="$1" \
  PARSE_JSONL="$2" \
  FUSED_JSONL="$3" \
  REPO_ROOT="$REPO_ROOT" \
  conda run --no-capture-output -n hull python - <<'PY'
from __future__ import annotations
import json
import os
from pathlib import Path
import sys

repo_root = Path(os.environ['REPO_ROOT']).resolve()
src = repo_root / 'intervention' / '2026-03-24_milestone_h0_hunyuanocr_sidecar' / 'src'
if str(src) not in sys.path:
    sys.path.insert(0, str(src))

from h0_sidecar.core import append_jsonl, build_fused_artifact, load_processed_sample_ids  # type: ignore

spot_path = Path(os.environ['SPOT_JSONL']).resolve()
parse_path = Path(os.environ['PARSE_JSONL']).resolve()
fused_path = Path(os.environ['FUSED_JSONL']).resolve()
processed = load_processed_sample_ids(fused_path)

def load_index(path: Path):
    index = {}
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                continue
            sample_id = payload.get('sample_id')
            if isinstance(sample_id, int):
                index[sample_id] = payload
    return index

spot = load_index(spot_path)
parse = load_index(parse_path)
all_ids = sorted(set(spot) | set(parse))
for sample_id in all_ids:
    if sample_id in processed:
        continue
    s = spot.get(sample_id)
    p = parse.get(sample_id)
    task_type = (s or p).get('task_type', '')
    question = (s or p).get('question', '')
    payload = build_fused_artifact(
        sample_id=sample_id,
        task_type=task_type,
        question=question,
        spotting_artifact=s,
        parsing_artifact=p,
    )
    append_jsonl(fused_path, payload)
PY
}

if [[ "$START_SERVERS" == "1" ]]; then
  echo "[INFO] START_SERVERS=1, starting two independent vLLM servers"
  start_server "$GPU0" "$PORT_SPOT" "$PID0_FILE"
  wait_for_server "$BASE_URL_SPOT" "spotting-server"
  echo "[INFO] Sleeping ${START_DELAY_SECONDS}s before starting parsing server"
  sleep "$START_DELAY_SECONDS"
  start_server "$GPU1" "$PORT_PARSE" "$PID1_FILE"
  wait_for_server "$BASE_URL_PARSE" "parsing-server"
else
  echo "[INFO] START_SERVERS=0, reusing existing servers"
  wait_for_server "$BASE_URL_SPOT" "spotting-server"
  wait_for_server "$BASE_URL_PARSE" "parsing-server"
fi

echo "[INFO] Running H000 compatibility via ${BASE_URL_SPOT}"
run_h0_client compatibility "$BASE_URL_SPOT" "${COMPAT_DIR}/h000_compatibility_smoke.json" 256 "${LOG_DIR}/h000_compatibility.log"

echo "[INFO] Running H001 spotting via ${BASE_URL_SPOT}"
run_h0_client spotting "$BASE_URL_SPOT" "${SPOT_DIR}/h001_spotting_00000_09999.jsonl" "$SPOT_TOKENS" "${LOG_DIR}/h001_spotting.log" &
PID_SPOT=$!

echo "[INFO] Running H002 parsing via ${BASE_URL_PARSE}"
run_h0_client parsing "$BASE_URL_PARSE" "${PARSE_DIR}/h002_parsing_00000_09999.jsonl" "$PARSE_TOKENS" "${LOG_DIR}/h002_parsing.log" &
PID_PARSE=$!

wait "$PID_SPOT" "$PID_PARSE"

echo "[INFO] Running H003 fusion"
run_fusion "${SPOT_DIR}/h001_spotting_00000_09999.jsonl" "${PARSE_DIR}/h002_parsing_00000_09999.jsonl" "${FUSED_DIR}/h003_fused_00000_09999.jsonl" > "${LOG_DIR}/h003_fused.log" 2>&1

echo "[INFO] Completed H0 run"
echo "[INFO] Compatibility: ${COMPAT_DIR}/h000_compatibility_smoke.json"
echo "[INFO] Spotting: ${SPOT_DIR}/h001_spotting_00000_09999.jsonl"
echo "[INFO] Parsing: ${PARSE_DIR}/h002_parsing_00000_09999.jsonl"
echo "[INFO] Fused: ${FUSED_DIR}/h003_fused_00000_09999.jsonl"
echo "[INFO] Logs: ${LOG_DIR}"
if [[ "$START_SERVERS" == "1" ]]; then
  echo "[INFO] Server logs: ${SERVER_LOG_DIR}"
  echo "[INFO] PID files: ${PID0_FILE} ${PID1_FILE}"
fi
