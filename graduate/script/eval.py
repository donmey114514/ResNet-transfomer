import argparse
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.formula_dataset import build_dataloader
from dataset.tokenizer import FormulaTokenizer
from model import FormulaRecognitionModel
from utils.metrics import exact_match_accuracy, token_accuracy
from utils.visualize import save_predictions


def parse_args():
    parser = argparse.ArgumentParser(description="评估公式识别模型")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test-labels", type=str, required=True)
    parser.add_argument("--vocab-path", type=str, required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--out-file", type=str, default="graduate/results/test_predictions.txt")
    parser.add_argument("--metric-file", type=str, default="graduate/results/test_metrics.json")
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

    loader = build_dataloader(
        label_file=args.test_labels,
        data_root=args.data_root,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train=False,
        image_size=args.image_size,
    )

    pred_texts, gt_texts, records = [], [], []
    offset = 0
    for batch in tqdm(loader, desc="Eval"):
        images = batch["images"].to(args.device)
        generated = model.greedy_decode(images, max_len=args.max_len)
        decoded = [tokenizer.decode(seq.tolist()) for seq in generated]

        pred_texts.extend(decoded)
        gt_texts.extend(batch["texts"])

        for i, (pred, gt) in enumerate(zip(decoded, batch["texts"])):
            records.append({"image": f"sample_{offset+i}", "gt": gt, "pred": pred})
        offset += len(decoded)

    em = exact_match_accuracy(pred_texts, gt_texts)
    token_acc = token_accuracy(pred_texts, gt_texts)

    save_predictions(args.out_file, records)
    Path(args.metric_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.metric_file, "w", encoding="utf-8") as f:
        json.dump({"exact_match": em, "token_accuracy": token_acc}, f, ensure_ascii=False, indent=2)

    print(f"Exact Match: {em:.4f}")
    print(f"Token Acc : {token_acc:.4f}")
    print(f"预测结果已保存到: {args.out_file}")
    print(f"指标结果已保存到: {args.metric_file}")


if __name__ == "__main__":
    main()
