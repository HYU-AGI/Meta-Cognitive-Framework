#!/bin/bash
set -e # 오류 발생 시 즉시 스크립트 종료

echo "Running Gradio Web Chat Script (dawon_agi_1year_qwen14b_baseline_v12)..."

# 스크립트 파일이 있는 디렉토리의 절대 경로를 찾습니다.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)

# 프로젝트 루트 디렉토리 (scripts 디렉토리의 상위)
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")

# 프로젝트 루트에서 src/run_chat_web.py 실행
# (run_chat_web.py가 src/ 에 있다고 가정)
python "$PROJECT_ROOT/src/run_chat_web.py"

echo "Gradio app execution finished."