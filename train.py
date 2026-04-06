import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.config import Config
from dataset.formula_dataset import FormulaDataset
from model.formula_model import FormulaModel
from utils.vocab import Vocab

def main():
    cfg = Config()
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

    vocab = Vocab(cfg.label_path)
    cfg.vocab_size = vocab.vocab_size

    dataset = FormulaDataset()
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    model = FormulaModel(cfg)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)

    for epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0

        for imgs, tgts in dataloader:
            tgt_input = tgts[:, :-1]
            tgt_output = tgts[:, 1:]

            logits = model(imgs, tgt_input)

            B, T, V = logits.shape
            logits = logits.reshape(B * T, V)
            tgt_output = tgt_output.reshape(B * T)

            loss = criterion(logits, tgt_output)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{cfg.epochs}], Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), os.path.join(cfg.checkpoint_dir, "formula_model.pth"))
    print("模型已保存。")

if __name__ == "__main__":
    main()