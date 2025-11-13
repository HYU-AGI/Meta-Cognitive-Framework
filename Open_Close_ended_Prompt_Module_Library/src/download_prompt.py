#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json

# 같은 디렉토리에 있는 prompt.py에서 불러온다고 가정
from prompts import reasoning_modules, select_prompt


def main():
    # 튜플을 리스트로 변환
    modules_list = list(reasoning_modules)

    data = {
        # 원본 모듈 텍스트 리스트
        "reasoning_modules": modules_list,

        # id와 함께 보고 싶을 때 편하도록 인덱스 붙인 버전도 추가
        "reasoning_modules_indexed": [
            {"id": idx, "text": text}
            for idx, text in enumerate(modules_list)
        ],

        # 포맷에 쓰일 프롬프트 템플릿
        "select_prompt": select_prompt.strip(),
    }

    # temp 폴더 생성
    os.makedirs("temp", exist_ok=True)

    out_path = os.path.join("temp", "select_prompt.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"saved json to: {out_path}")


if __name__ == "__main__":
    main()
