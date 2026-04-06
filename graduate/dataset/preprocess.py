import json
from pathlib import Path
from typing import Dict, List


def load_annotations(label_file: str) -> List[Dict[str, str]]:
    path = Path(label_file)
    if not path.exists():
        raise FileNotFoundError(f"标注文件不存在: {label_file}")

    samples: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_id, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"第 {line_id} 行 JSON 解析失败") from exc

            if "image" not in obj or "formula" not in obj:
                raise ValueError(f"第 {line_id} 行缺少 image 或 formula 字段")

            samples.append({"image": obj["image"], "formula": obj["formula"]})

    if not samples:
        raise ValueError(f"标注文件为空: {label_file}")
    return samples
