#!/bin/bash
set -e # 스크립트 실행 중 오류가 발생하면 즉시 중단합니다.

echo "🚀 Downloadinging prompts..."

python "./Open_Close_ended_Prompt_Module_Library/src/download_prompt.py"

echo "✅ Downloading prompt finished successfully."


echo "🚀 Starting Training..."

python "./Multi-Objective-Reinforcement-Learning/src/trainer/run_train.py"

echo "✅ Training script finished successfully."