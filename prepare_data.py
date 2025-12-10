import argparse
import json
from pathlib import Path
import re
from typing import List, Tuple


INSTRUCTION = "將下面的文字改寫成我部落格一貫的中文技術文章風格，保留原本的技術內容。"


def strip_front_matter(text: str) -> str:
    """
    粗略移除 Zola / Hugo 這類 front matter，支援 +++ 或 --- 包起來的區塊。
    找不到就原樣返回。
    """
    lines = text.splitlines()
    if not lines:
        return text

    first = lines[0].strip()
    if first not in ("+++", "---"):
        return text

    delim = first
    end_idx = None
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == delim:
            end_idx = i
            break

    if end_idx is None:
        # 沒有正常結束，就不要亂砍
        return text

    body_lines = lines[end_idx + 1 :]
    return "\n".join(body_lines).lstrip()


def remove_code_blocks(text: str) -> str:
    """
    把 ```code``` 區塊整段移除，避免 input 太長又有程式碼。
    """
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def markdown_to_plain(text: str) -> str:
    """
    粗暴把 Markdown「去風格化」，當作 input。

    做的事情大致上：
    - 移除 front matter（外面已處理）
    - 移除 code block
    - 把 #, ##, ### 這類標題前綴拿掉
    - 把條列開頭的 -, *, 數字. 拿掉
    - 簡單移除連結語法 [text](url)
    - 合併多餘空行
    """

    text = remove_code_blocks(text)

    # 移除標題前綴 # / ## / ### ...
    lines = text.splitlines()
    new_lines: List[str] = []
    for line in lines:
        stripped = line.lstrip()

        # 標題：# xxx → 只留文字
        if stripped.startswith("#"):
            stripped = stripped.lstrip("#").strip()

        # 條列：- xxx / * xxx / 1. xxx
        stripped = re.sub(r"^[-*]\s+", "", stripped)
        stripped = re.sub(r"^\d+\.\s+", "", stripped)

        new_lines.append(stripped)

    text = "\n".join(new_lines)

    # 把 [text](url) → text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # 把多個空行變成一個
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def split_into_chunks(text: str, max_chars: int = 1500) -> List[str]:
    """
    把長文切成多個 chunk，每個 chunk 不超過 max_chars。
    先用 "## " 當區塊，再必要時依長度粗切。
    """
    if len(text) <= max_chars:
        return [text]

    # 先按二級標題切
    parts = re.split(r"(\n## .*)", text)
    # re.split 會保留分隔符，所以組回去
    chunks_raw: List[str] = []
    cur = ""
    for part in parts:
        if not part:
            continue
        if part.startswith("\n## "):
            # 新小節：先把前一段存起來
            if cur:
                chunks_raw.append(cur)
                cur = ""
        cur += part
    if cur:
        chunks_raw.append(cur)

    # 如果還是太長，再按長度切
    chunks: List[str] = []
    for c in chunks_raw:
        if len(c) <= max_chars:
            chunks.append(c.strip())
        else:
            # 粗暴每 max_chars 切一段
            for i in range(0, len(c), max_chars):
                chunks.append(c[i : i + max_chars].strip())

    # 移除空 chunk
    return [c for c in chunks if c]


def process_markdown_file(md_path: Path) -> List[Tuple[str, str]]:
    """
    處理單一 .md 檔案，回傳多筆 (input, output) pair。
    一篇文章可能切成多個 chunk。
    """
    raw = md_path.read_text(encoding="utf-8")
    body = strip_front_matter(raw).strip()
    if not body:
        return []

    # output: 原始 markdown（該 chunk），保留你的風格
    # input: 去 markdown / 去條列 / 去標題 的簡化版
    pairs: List[Tuple[str, str]] = []

    chunks = split_into_chunks(body, max_chars=1500)
    for chunk in chunks:
        plain = markdown_to_plain(chunk)
        if not plain or not chunk.strip():
            continue
        pairs.append((plain, chunk.strip()))

    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--content-dir",
        type=str,
        default="content",
        help="Zola markdown 文章所在資料夾（會遞迴掃描 .md）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/train.jsonl",
        help="輸出的 jsonl 檔案路徑",
    )
    args = parser.parse_args()

    content_dir = Path(args.content_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    md_files = sorted(content_dir.rglob("*.md"))
    if not md_files:
        print(f"在 {content_dir} 底下沒有找到任何 .md 檔案。")
        return

    print(f"找到 {len(md_files)} 個 markdown 檔案，開始轉換...")

    n_samples = 0
    with output_path.open("w", encoding="utf-8") as f_out:
        for md in md_files:
            pairs = process_markdown_file(md)
            if not pairs:
                continue
            for inp, out in pairs:
                record = {
                    "instruction": INSTRUCTION,
                    "input": inp,
                    "output": out,
                }
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_samples += 1

    print(f"完成！輸出 {n_samples} 筆訓練樣本到 {output_path}")


if __name__ == "__main__":
    main()
