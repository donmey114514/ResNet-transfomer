import torch
import torch.nn as nn

from .backbone import ResNetEncoder
from .transformer_decoder import TransformerTextDecoder


class FormulaRecognitionModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 4,
        pretrained_backbone: bool = False,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id

        self.encoder = ResNetEncoder(d_model=d_model, pretrained=pretrained_backbone)
        self.decoder = TransformerTextDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
        )

    def forward(self, images: torch.Tensor, decoder_input: torch.Tensor) -> torch.Tensor:
        memory = self.encoder(images)
        padding_mask = decoder_input.eq(self.pad_id)
        logits = self.decoder(memory, decoder_input, tgt_padding_mask=padding_mask)
        return logits

    @torch.no_grad()
    def greedy_decode(self, images: torch.Tensor, max_len: int = 256) -> torch.Tensor:
        memory = self.encoder(images)
        batch_size = images.size(0)
        generated = torch.full(
            (batch_size, 1),
            fill_value=self.bos_id,
            dtype=torch.long,
            device=images.device,
        )

        finished = torch.zeros(batch_size, dtype=torch.bool, device=images.device)
        for _ in range(max_len):
            logits = self.decoder(memory, generated)
            next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            finished |= next_token.squeeze(1).eq(self.eos_id)
            if finished.all():
                break

        return generated
