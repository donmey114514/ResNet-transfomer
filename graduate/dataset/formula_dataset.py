from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .augment import build_transforms
from .preprocess import load_annotations
from .tokenizer import FormulaTokenizer


class FormulaDataset(Dataset):
    def __init__(
        self,
        label_file: str,
        data_root: str,
        tokenizer: FormulaTokenizer,
        train: bool = True,
        image_size: int = 256,
    ):
        self.samples = load_annotations(label_file)
        self.data_root = Path(data_root)
        self.tokenizer = tokenizer
        self.transform = build_transforms(train=train, image_size=image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[index]
        image_path = self.data_root / sample["image"]
        if not image_path.exists():
            raise FileNotFoundError(f"图像不存在: {image_path}")

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        token_ids = self.tokenizer.encode(sample["formula"], add_special_tokens=True)
        token_tensor = torch.tensor(token_ids, dtype=torch.long)

        return {
            "image": image,
            "tokens": token_tensor,
            "text": sample["formula"],
        }


def collate_fn(batch: List[Dict], pad_id: int):
    images = torch.stack([x["image"] for x in batch], dim=0)
    tokens = [x["tokens"] for x in batch]
    token_lens = torch.tensor([len(t) for t in tokens], dtype=torch.long)
    tokens = pad_sequence(tokens, batch_first=True, padding_value=pad_id)

    decoder_input = tokens[:, :-1]
    decoder_target = tokens[:, 1:]

    return {
        "images": images,
        "decoder_input": decoder_input,
        "decoder_target": decoder_target,
        "lengths": token_lens - 1,
        "texts": [x["text"] for x in batch],
    }


def build_dataloader(
    label_file: str,
    data_root: str,
    tokenizer: FormulaTokenizer,
    batch_size: int,
    num_workers: int = 4,
    train: bool = True,
    image_size: int = 256,
):
    dataset = FormulaDataset(
        label_file=label_file,
        data_root=data_root,
        tokenizer=tokenizer,
        train=train,
        image_size=image_size,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_id),
    )
