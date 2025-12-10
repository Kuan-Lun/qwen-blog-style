import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LORA_DIR = "qwen25_blog_style_lora"
MAX_NEW_TOKENS = 1024
TEMPERATURE = 0.6
TOP_P = 0.9


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def build_prompt(user_text: str) -> str:
    instruction = (
        "將下面的文字改寫成我部落格一貫的中文技術文章風格，保留原本的技術內容。"
    )
    prompt = f"""你是一位中文技術部落客，風格清楚、有條理，善於使用 Markdown 小節與條列。

指令：
{instruction}

輸入：
{user_text.strip()}

請用「我一貫的部落格寫作風格」改寫上面的內容，並直接輸出改寫後的完整文章（使用 Markdown）：
"""
    return prompt


def main():
    print(
        "請貼上要改寫的文章內容，按 Ctrl+D (Linux/macOS) 或 Ctrl+Z+Enter (Windows) 結束輸入："
    )
    user_input = sys.stdin.read().strip()
    if not user_input:
        print("未輸入任何內容，結束。")
        return

    device = get_device()
    dtype = torch.float16 if device in ["cuda", "mps"] else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model on device={device}, dtype={dtype} ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        trust_remote_code=True,
    )

    if device != "cpu":
        base_model.to(device)

    model = PeftModel.from_pretrained(base_model, LORA_DIR)
    model.to(device)
    model.eval()

    prompt = build_prompt(user_input)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if prompt in generated:
        generated = generated.split(prompt, 1)[-1].strip()

    print("\n================ 改寫結果 ================\n")
    print(generated)


if __name__ == "__main__":
    main()
