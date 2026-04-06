import os
import torch
from PIL import Image
from torchvision import transforms

from model.formula_model import FormulaModel
from config.config import Config
from utils.vocab import Vocab


def greedy_decode(model, img, max_len, start_token_id, eos_token_id):
    model.eval()

    generated = torch.tensor([[start_token_id]], dtype=torch.long)

    with torch.no_grad():
        for _ in range(max_len - 1):
            logits = model(img, generated)           # [1, T, vocab_size]
            next_token_logits = logits[:, -1, :]     # [1, vocab_size]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=1)

            if next_token.item() == eos_token_id:
                break

    return generated


def main():
    cfg = Config()
    vocab = Vocab(cfg.label_path)
    cfg.vocab_size = vocab.vocab_size

    model = FormulaModel(cfg)
    model_path = os.path.join(cfg.checkpoint_dir, "formula_model.pth")
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((cfg.img_height, cfg.img_width)),
        transforms.ToTensor()
    ])

    image_dir = os.path.join(cfg.data_dir, "images")
    image_files = sorted(os.listdir(image_dir))

    for image_name in image_files:
        image_path = os.path.join(image_dir, image_name)

        image = Image.open(image_path).convert("RGB")
        image = transform(image).unsqueeze(0)

        pred_tokens = greedy_decode(
            model=model,
            img=image,
            max_len=cfg.max_seq_len,
            start_token_id=vocab.token_to_id["<bos>"],
            eos_token_id=vocab.token_to_id["<eos>"]
        )

        token_ids = pred_tokens[0].tolist()
        tokens = vocab.decode(token_ids)

        clean_tokens = []
        for t in tokens:
            if t == "<bos>":
                continue
            if t == "<eos>":
                break
            if t == "<pad>":
                continue
            clean_tokens.append(t)

        decoded = vocab.detokenize(clean_tokens)

        print(f"{image_name} -> {decoded}")


if __name__ == "__main__":
    main()