import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.augment import build_transforms
from dataset.tokenizer import FormulaTokenizer
from model import FormulaRecognitionModel


def parse_args():
    parser = argparse.ArgumentParser(description="单图公式识别推理")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--vocab-path", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()

    tokenizer = FormulaTokenizer.load(args.vocab_path)
    model = FormulaRecognitionModel(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
    ).to(args.device)

    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"图片不存在: {args.image}")

    transform = build_transforms(train=False, image_size=args.image_size)
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(args.device)

    with torch.no_grad():
        pred_ids = model.greedy_decode(image, max_len=args.max_len)[0].tolist()
    pred_text = tokenizer.decode(pred_ids)

    print("预测公式:")
    print(pred_text)


if __name__ == "__main__":
    main()
