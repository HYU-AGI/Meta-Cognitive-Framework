import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
from typing import List, Tuple, Dict, Generator

# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

# --- 1. 모델 및 토크나이저 로드 (스크립트 시작 시 한 번만) ---
print("Loading model and tokenizer...")
model_name = "leadawon/dawon_agi_1year_qwen14b_baseline_v12"

try:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print("Model and tokenizer loaded successfully.")
except Exception as e:
    print(f"Error loading model or tokenizer: {e}")
    exit()

# --- 2. 시스템 프롬프트 정의 ---
# [수정됨] 딕셔너리 뒤의 쉼표(,)를 제거하여 튜플이 아닌 딕셔너리가 되도록 수정
SYSTEM_PROMPT = {"role": "system", "content": "Your name is HYUAGI, created by Hanyang University AI-LAB. You are a helpful assistant."}

# --- 3. (신규) Chatbot UI 포맷을 생성하는 헬퍼 함수 ---
def build_ui_history(history_state: List[Dict[str, str]]) -> List[Tuple[str, str]]:
    """
    Gradio의 Chatbot 컴포넌트가 요구하는 [[user, assist], ...] 포맷을 생성합니다.
    """
    chatbot_ui_history = []
    # (index 0은 시스템 프롬프트이므로 1부터 시작)
    for i in range(1, len(history_state), 2):
        user_msg = history_state[i]["content"]
        
        # 짝이 맞는 assistant 응답이 있는지 확인
        if (i + 1) < len(history_state) and history_state[i+1]["role"] == "assistant":
            assistant_msg = history_state[i+1]["content"]
            chatbot_ui_history.append([user_msg, assistant_msg])
        else:
            # 짝이 안 맞으면 (즉, 사용자가 방금 메시지를 보냈으면) None으로 표시
            chatbot_ui_history.append([user_msg, None]) 
    return chatbot_ui_history


# --- 4. Gradio가 호출할 메인 추론 함수 (제너레이터로 변경) ---
def predict(user_input: str, 
            history_state: List[Dict[str, str]]) -> Generator[List, None, None]:
    """
    Gradio 인터페이스가 호출하는 함수 (스트리밍/로딩을 위해 yield 사용)
    
    Yields:
        [Chatbot UI, State, 전송 버튼, 입력창]
    """
    
    # 4-1. 대화 내역(history_state)에 사용자 입력 추가
    history_state.append({"role": "user", "content": user_input})
    
    # 4-2. UI 업데이트 (1단계): 사용자 메시지 표시 + 로딩 시작
    chatbot_ui_history = build_ui_history(history_state)
    
    # [UI업데이트1]: 챗봇창, state, "생각 중..." 버튼, 빈 입력창
    yield [
        chatbot_ui_history, 
        history_state, 
        gr.Button(value="생각 중...", interactive=False), 
        "" 
    ]

    try:
        # 4-3. 프롬프트 템플릿 적용 (전체 대화 내역 사용)
        text = tokenizer.apply_chat_template(
            history_state, # [SYSTEM_PROMPT, user1, assist1, user2, ...]
            tokenize=False,
            add_generation_prompt=True
        )
        
        # 4-4. 모델 입력 준비
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
        input_length = model_inputs.input_ids.shape[1]

        # 4-5. 모델 추론 (응답 생성) - (느린 부분)
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=512
        )
        new_generated_ids = generated_ids[:, input_length:]
        response = tokenizer.batch_decode(new_generated_ids, skip_special_tokens=True)[0]
        
        # 4-6. 대화 내역(history_state)에 모델 응답 추가
        history_state.append({"role": "assistant", "content": response})

        # 4-7. UI 업데이트 (2단계): 모델 응답 표시
        final_chatbot_ui_history = build_ui_history(history_state)

    except Exception as e:
        print(f"Error during inference: {e}")
        # 오류 발생 시, 마지막 사용자 입력을 제거하여 대화가 꼬이지 않게 함
        if history_state and history_state[-1]["role"] == "user":
            history_state.pop()
        
        # UI에는 오류 메시지를 표시
        final_chatbot_ui_history = build_ui_history(history_state)
        final_chatbot_ui_history.append([user_input, f"**오류 발생:** {e}"])
        
    # [UI업데이트2]: 최종 챗봇창, 최종 state, "전송" 버튼 (활성화), 빈 입력창
    yield [
        final_chatbot_ui_history, 
        history_state, 
        gr.Button(value="전송", interactive=True), 
        ""
    ]


# --- 5. Gradio UI 빌드 및 실행 ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    
    # [브랜딩 수정]
    gr.Markdown(
        """
        # 💬 HYU-AGI Chat
        (Baseline Model: leadawon/dawon_agi_1year_qwen14b_baseline_v12)
        """
    )
    
    # 5-1. [UI] 채팅창
    chatbot_ui = gr.Chatbot(label="Chat", height=600, bubble_full_width=False)
    
    # 5-2. [State] 실제 대화 내역 (messages 리스트)
    chat_history_state = gr.State([SYSTEM_PROMPT]) # 이제 [Dict]로 올바르게 초기화됩니다.
    
    # 5-3. [UI] 입력창과 버튼을 가로로 배치 (Row)
    with gr.Row():
        txt_input = gr.Textbox(
            label="Your message",
            placeholder="메시지를 입력하세요...",
            lines=2,
            scale=8  # 입력창 너비 비율
        )
        btn_submit = gr.Button(
            value="전송", 
            variant="primary", # 버튼에 색상 강조
            scale=1  # 버튼 너비 비율
        )

    # 5-4. [Event] '전송' 버튼을 클릭했을 때
    #      (predict 함수가 generator이므로, yield마다 outputs가 업데이트됨)
    btn_submit.click(
        fn=predict,
        inputs=[txt_input, chat_history_state],
        outputs=[chatbot_ui, chat_history_state, btn_submit, txt_input]
    )
    
    # 5-5. [Event] 텍스트 입력창에서 'Enter' (Submit)를 눌렀을 때
    txt_input.submit(
        fn=predict,
        inputs=[txt_input, chat_history_state],
        outputs=[chatbot_ui, chat_history_state, btn_submit, txt_input]
    )

if __name__ == "__main__":
    print("Launching Gradio app... http://127.0.0.1:7860")
    demo.queue() # .queue()를 호출해야 여러 사용자 처리 및 로딩 상태가 원활합니다.
    demo.launch(share=True)