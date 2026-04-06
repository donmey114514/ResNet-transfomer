from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

from config.config import Config
from utils.vocab import Vocab


class FormulaDataset(Dataset):
    def __init__(self):
        self.cfg = Config()
        self.vocab = Vocab(self.cfg.label_path)

        self.image_dir = Path(self.cfg.data_dir) / "images"
        self.label_path = Path(self.cfg.data_dir) / "labels.txt"

        self.samples = []
        self.transform = transforms.Compose([
            transforms.Resize((self.cfg.img_height, self.cfg.img_width)),
            transforms.ToTensor()
        ])

        self._load_labels()

    def _load_labels(self):
        with open(self.label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    continue

                image_name, formula = parts
                self.samples.append((image_name, formula))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_name, formula = self.samples[idx]

        image_path = self.image_dir / image_name
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        token_ids = self.vocab.encode_text(formula)
        token_ids = [self.vocab.token_to_id["<bos>"]] + token_ids + [self.vocab.token_to_id["<eos>"]]

        if len(token_ids) < self.cfg.max_seq_len:
            token_ids += [self.vocab.token_to_id["<pad>"]] * (self.cfg.max_seq_len - len(token_ids))
        else:
            token_ids = token_ids[:self.cfg.max_seq_len]

        tgt = torch.tensor(token_ids, dtype=torch.long)
        return image, tgt