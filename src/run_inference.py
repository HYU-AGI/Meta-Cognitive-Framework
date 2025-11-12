import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def run_model_inference():
    """
    leadawon/dawon_agi_1year_qwen14b_baseline_v12 모델을 로드하고 추론을 실행합니다.
    """
    model_name = "leadawon/dawon_agi_1year_qwen14b_baseline_v12"
    
    print(f"Loading model: {model_name}...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )
        print("Model loaded successfully.")

        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("Tokenizer loaded successfully.")

    except Exception as e:
        print(f"Error loading model or tokenizer: {e}")
        return

    prompt = "Give me a short introduction to large language model."
    messages = [
        {"role": "system", "content": "You are assitant, created by Hanyang University AI-LAB. You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]

    print(f"\nApplying chat template for prompt: '{prompt}'")
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    print("Generating response...")
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    print("\n--- Model Response ---")
    print(response)
    print("----------------------\n")
    print("Inference complete.")

if __name__ == "__main__":
    run_model_inference()