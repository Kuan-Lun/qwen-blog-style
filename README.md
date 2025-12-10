# Qwen Blog Style Finetune

微調 **Qwen2.5-7B-Instruct**，讓模型學習「寫出與我的部落格相同風格的技術文章」
輸入任意技術內容 → 輸出具有我 Markdown 風格、段落結構、語氣的改寫版本。

本專案示範：

* 如何將大量個人 Markdown 技術文章轉成訓練資料
* 如何使用 LoRA 微調 Qwen 模型
* 如何在 macOS (M1/M2/M3) 上以低資源完成 LLM 微調
* 如何提供一支簡單的推論腳本生成改寫後文章

---

# 1. 專案架構

```
qwen-blog-style/
│
├── prepare_data.py        # 將 Markdown 文章轉換成微調資料
├── train.py               # 使用 LoRA 進行 SFT 微調
├── infer.py               # 用於推論，將任意文章改寫成 blog 風格
│
├── content/               # 放你的 Zola Markdown 文章
├── data/
│     └── train.jsonl      # 轉出的訓練資料
│
└── qwen25_blog_style_lora/ (訓練完成後自動生成)
```

---

# 2. 安裝方式（使用 uv）

專案已採用 **uv** 作為環境管理工具。

```bash
uv venv --python 3.13
uv add transformers accelerate datasets peft trl sentencepiece tqdm
```

---

# 3. 準備訓練資料

把你的 Zola Markdown 文章放到：

```
content/
    post1.md
    post2.md
    ...
```

然後執行資料轉換：

```bash
uv run prepare_data.py
```

會生成：

```
data/train.jsonl
```

資料格式為：

```json
{
  "instruction": "將下面的文字改寫成我部落格一貫的中文技術文章風格，保留原本的技術內容。",
  "input": "（已去除 Markdown 的原文）",
  "output": "（你的 Markdown 原文，模型要學習的風格）"
}
```

---

# 4. 開始微調（LoRA）

```bash
uv run train.py
```

訓練完成後，LoRA 權重會輸出到：

```
qwen25_blog_style_lora/
```

你可以將此資料夾與 base 模型一起載入，或 merge 成完整模型。

---

# 5. 推論（將文章改寫成你的 Blog 風格）

```bash
uv run infer.py
```

出現提示後貼上文章內容：

```
請貼上要改寫的文章內容...
```

模型會輸出以你部落格風格撰寫的技術文章（Markdown 格式）。

---

# 6. 技術細節

### 微調方法

* 使用 **LoRA (Low-Rank Adaptation)**
* 只訓練少量參數，Mac M-series 也能執行
* 避免 bitsandbytes（不支援 macOS）

### Model

* Base model: **Qwen2.5-7B-Instruct**
* Optimized for: 中文技術文章改寫、Markdown 結構生成

### Why Qwen2.5-7B？

* 中文能力強
* 生成 Markdown 表現好
* 7B 參數適合個人電腦微調

---

# 7. 可能遇到的問題（FAQ）

### MPS 記憶體不足 / kernel restart？

降低訓練參數：

在 `train.py`：

```python
BATCH_SIZE = 1
GRAD_ACCUM = 4
MAX_LENGTH = 512
```

### prepare_data 轉出的輸入文字太長？

調整：

```python
split_into_chunks(max_chars=1200)
```

### infer.py 生成結果太短？

調整：

```python
MAX_NEW_TOKENS = 1024
TEMPERATURE = 0.6
TOP_P = 0.9
```

---

# 8. License

本專案使用之模型 **Qwen2.5-7B-Instruct** 依其官方授權條款。

