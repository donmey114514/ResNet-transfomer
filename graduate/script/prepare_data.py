import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.preprocess import load_annotations
from dataset.tokenizer import FormulaTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="构建公式词表")
    parser.add_argument("--train-labels", type=str, required=True)
    parser.add_argument("--vocab-out", type=str, required=True)
    parser.add_argument("--min-freq", type=int, default=1)
    parser.add_argument("--max-size", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    samples = load_annotations(args.train_labels)
    formulas = [x["formula"] for x in samples]
    tokenizer = FormulaTokenizer.build_from_formulas(
        formulas, min_freq=args.min_freq, max_size=args.max_size
    )
    tokenizer.save(args.vocab_out)
    print(f"词表已保存: {args.vocab_out}, vocab_size={tokenizer.vocab_size}")


if __name__ == "__main__":
    main()
