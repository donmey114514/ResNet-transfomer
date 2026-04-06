import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.formula_dataset import build_dataloader
from dataset.tokenizer import FormulaTokenizer
from model import FormulaRecognitionModel
from utils.metrics import exact_match_accuracy
from utils.train_utils import AverageMeter, save_checkpoint, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="训练公式识别模型")
    parser.add_argument("--train-labels", type=str, required=True)
    parser.add_argument("--val-labels", type=str, required=True)
    parser.add_argument("--vocab-path", type=str, required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--save-dir", type=str, default="graduate/checkpoint")

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def validate(model, loader, tokenizer, device, max_len):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    loss_meter = AverageMeter()
    pred_texts, gt_texts = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Val", leave=False):
            images = batch["images"].to(device)
            decoder_input = batch["decoder_input"].to(device)
            decoder_target = batch["decoder_target"].to(device)

            logits = model(images, decoder_input)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), decoder_target.reshape(-1))
            loss_meter.update(loss.item(), n=images.size(0))

            generated = model.greedy_decode(images, max_len=max_len)
            pred_texts.extend(tokenizer.decode(seq.tolist()) for seq in generated)
            gt_texts.extend(batch["texts"])

    em_acc = exact_match_accuracy(pred_texts, gt_texts)
    return loss_meter.avg, em_acc


def main():
    args = parse_args()
    seed_everything(args.seed)

    tokenizer = FormulaTokenizer.load(args.vocab_path)

    train_loader = build_dataloader(
        label_file=args.train_labels,
        data_root=args.data_root,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train=True,
        image_size=args.image_size,
    )
    val_loader = build_dataloader(
        label_file=args.val_labels,
        data_root=args.data_root,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train=False,
        image_size=args.image_size,
    )

    model = FormulaRecognitionModel(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
    ).to(args.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    best_em = -1.0
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_meter = AverageMeter()

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch in progress:
            images = batch["images"].to(args.device)
            decoder_input = batch["decoder_input"].to(args.device)
            decoder_target = batch["decoder_target"].to(args.device)

            logits = model(images, decoder_input)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), decoder_target.reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            loss_meter.update(loss.item(), n=images.size(0))
            progress.set_postfix(loss=f"{loss_meter.avg:.4f}")

        val_loss, val_em = validate(model, val_loader, tokenizer, args.device, args.max_len)
        print(f"[Epoch {epoch}] train_loss={loss_meter.avg:.4f}, val_loss={val_loss:.4f}, val_em={val_em:.4f}")

        latest_path = save_dir / "latest.pt"
        save_checkpoint(
            str(latest_path),
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_em": val_em,
                "tokenizer": tokenizer.token_to_id,
            },
        )

        if val_em > best_em:
            best_em = val_em
            best_path = save_dir / "best.pt"
            save_checkpoint(
                str(best_path),
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_em": val_em,
                    "tokenizer": tokenizer.token_to_id,
                },
            )
            print(f"发现更优模型，已保存: {best_path}")


if __name__ == "__main__":
    main()
