import os
#os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def run_chat_session():
    """
    leadawon/dawon_agi_1year_qwen14b_baseline_v12 모델을 로드하고
    사용자와 대화형 챗 세션을 시작합니다.
    """
    model_name = "leadawon/dawon_agi_1year_qwen14b_baseline_v12"
    
    # --- 1. 모델 및 토크나이저 로드 (세션 시작 시 한 번만) ---
    print(f"Loading model: {model_name}...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"  # 사용 가능한 GPU에 모델을 자동으로 분배
        )
        print("Model loaded successfully.")

        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("Tokenizer loaded successfully.")

    except Exception as e:
        print(f"Error loading model or tokenizer: {e}")
        return

    # --- 2. 대화 기록 (History) 초기화 ---
    # 시스템 프롬프트를 처음에 추가합니다.
    messages = [
        {"role": "system", "content": "Your name is HYUAGI, created by Hanyang University AI-LAB. You are a helpful assistant."},
    ]
    
    print("\n--- Chat Start ---")
    print("대화를 시작합니다. (종료하시려면 'exit', 'quit' 또는 '종료'를 입력하세요.)\n")

    # --- 3. 대화 루프 (Chat Loop) ---
    while True:
        try:
            # 3-1. 사용자 입력 받기
            user_input = input("You: ")

            # 3-2. 종료 명령어 확인
            if user_input.lower() in ["exit", "quit", "종료"]:
                print("채팅을 종료합니다.")
                break
            
            # 3-3. 대화 기록에 사용자 입력 추가
            messages.append({"role": "user", "content": user_input})

            # 3-4. 프롬프트 템플릿 적용 (전체 대화 기록 사용)
            # apply_chat_template이 전체 대화 내역을 모델 형식에 맞게 변환
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True # 어시스턴트가 응답할 차례임을 알림
            )
            
            # 3-5. 모델 입력 준비
            model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

            # 3-6. 모델 추론 (응답 생성)
            # 참고: 대화가 길어지면 text의 길이도 길어집니다.
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=512 # 새로 생성할 최대 토큰 수
            )
            
            # 3-7. 입력 토큰을 제외한 '새로 생성된 응답' 부분만 디코딩
            # model_inputs.input_ids.shape[1]은 'text'의 토큰 길이입니다.
            input_length = model_inputs.input_ids.shape[1]
            # 생성된 ID(generated_ids)에서 입력 ID 길이를 제외한 뒷부분만 선택
            new_generated_ids = generated_ids[:, input_length:]

            response = tokenizer.batch_decode(new_generated_ids, skip_special_tokens=True)[0]

            # 3-8. 응답 출력
            print(f"Assistant: {response}")

            # 3-9. 대화 기록에 모델 응답 추가 (다음 턴을 위해)
            messages.append({"role": "assistant", "content": response})

        except KeyboardInterrupt: # Ctrl+C 로 종료 시
            print("\n강제 종료되었습니다.")
            break
        except Exception as e:
            print(f"추론 중 오류가 발생했습니다: {e}")
            # 오류 발생 시, 마지막 사용자 입력을 제거하여 대화가 꼬이지 않게 할 수 있습니다.
            if messages and messages[-1]["role"] == "user":
                 messages.pop()
            print("이전 대화로 돌아갑니다. 다시 시도해주세요.")


if __name__ == "__main__":
    run_chat_session()