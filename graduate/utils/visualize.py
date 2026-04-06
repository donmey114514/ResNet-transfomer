from pathlib import Path


def save_predictions(path: str, records: list[dict]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in records:
            f.write(f"image={item['image']}\n")
            f.write(f"gt   ={item['gt']}\n")
            f.write(f"pred ={item['pred']}\n")
            f.write("-" * 60 + "\n")
