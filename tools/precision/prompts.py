#!/usr/bin/env python3
"""Emit three independent coding prefixes for a native sensitivity sweep."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_a3b import QwenTokenizer, default_mlx_dir
from serve_openai import format_qwen_prompt

EXAMPLES = [
    ("Python function computing the moving average of three readings.",
     "```python\ndef moving_average(samples):\n    return [(a + b + c) / 3 for a, b, c in zip(samples, samples[1:], samples[2:])]\n```"),
    ("JavaScript function to remove all empty strings from a list of tags.",
     "```javascript\nfunction cleanTags(tags) {\n  return tags.filter(tag => tag.length > 0);\n}\n```"),
    ("SQLite query to compute the maximum rent of inhabited apartments in each zip code.",
     "```sql\nSELECT zip_code, MAX(rent) AS max_rent\nFROM apartments\nWHERE occupied = 1\nGROUP BY zip_code\nORDER BY zip_code;\n```"),
]


if __name__ == "__main__":
    tokenizer = QwenTokenizer(default_mlx_dir() / "tokenizer.json")
    for prompt, answer in EXAMPLES:
        text = format_qwen_prompt([dict(role="user", content=prompt)], disable_thinking=True)
        print(*tokenizer.encode(text + answer))
