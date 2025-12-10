from typing import Dict

from datasets import load_dataset
from transformers import AutoTokenizer
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

# ========== 設定區 ==========
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DATA_PATH = "data/train.jsonl"
OUTPUT_DIR = "qwen25_blog_style_lora"

BATCH_SIZE = 1  # Mac 上建議先用 1，比較不容易 OOM
GRAD_ACCUM = 8  # 累積梯度，相當於 effective batch size = 8
LR = 2e-4
NUM_EPOCHS = 3
MAX_LENGTH = 1024  # 對齊 SFTConfig 的 max_length 參數
# ============================


def build_prompt(example: Dict) -> str:
    """
    把一筆 {"instruction","input","output"} 轉成單一訓練文字（string）。
    """
    instruction = example["instruction"].strip()
    inp = example["input"].strip()
    out = example["output"].strip()

    prompt = f"""你是一位中文技術部落客，風格清楚、有條理，善於使用 Markdown 小節與條列。

指令：
{instruction}

輸入：
{inp}

請用「我一貫的部落格寫作風格」改寫上面的內容，並直接輸出改寫後的完整文章（使用 Markdown）：

答案：
{out}
"""
    return prompt


def main():
    # 1. 載入原始 jsonl 資料
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")

    # 2. 直接 map 成單一欄位 "text"（每一筆都是 string，不是 list）
    def map_fn(example: Dict):
        return {"text": build_prompt(example)}

    dataset = dataset.map(map_fn, remove_columns=dataset.column_names)

    # 3. LoRA 設定（讓 SFTTrainer 幫你套在 Qwen 上）
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    # 4. SFTConfig：訓練參數 + from_pretrained 參數
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        num_train_epochs=NUM_EPOCHS,
        logging_steps=5,
        save_steps=100,
        save_total_limit=2,
        max_length=MAX_LENGTH,  # 由 TRL 控制序列長度
        report_to=[],  # 不用 wandb / tensorboard
        model_init_kwargs={
            # 交給 transformers.AutoModelForCausalLM.from_pretrained 使用
            "torch_dtype": "float16",  # 在 MPS / CUDA 上會走 half precision
            "trust_remote_code": True,
        },
    )

    # 5. 核心：直接把 MODEL_NAME 字串 + 已處理好的 dataset 丟給 SFTTrainer
    trainer = SFTTrainer(
        MODEL_NAME,
        train_dataset=dataset,
        args=sft_config,
        peft_config=peft_config,
    )

    # 6. 開始訓練 + 儲存 LoRA 權重
    trainer.train()
    trainer.save_model(OUTPUT_DIR)

    # 順便把 tokenizer 存一份（之後 infer.py 會用到）
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"微調完成，模型已儲存到: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
