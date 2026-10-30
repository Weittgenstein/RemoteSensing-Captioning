
import torch
import torch.nn as nn


PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3


class ScratchBaseline(nn.Module):
    """Randomly initialized CNN encoder + Transformer decoder."""

    def __init__(
        self,
        vocab_size,
        d_model=256,
        max_len=40,
    ):
        super().__init__()

        self.max_len = max_len

        # 224 -> 112 -> 56 -> 28 -> 14
        layers = []
        in_channels = 3

        for out_channels in (32, 64, 128, d_model):
            layers.extend([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                ),
                nn.BatchNorm2d(out_channels),
                nn.GELU(),
            ])
            in_channels = out_channels

        self.encoder = nn.Sequential(*layers)

        # 14 x 14 = 196 spatial visual tokens.
        self.visual_pos = nn.Parameter(
            torch.randn(1, 196, d_model) * 0.02
        )

        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=PAD_ID,
        )

        self.text_pos = nn.Embedding(max_len, d_model)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=1024,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=2,
        )

        self.norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)

    def encode_images(self, images):
        features = self.encoder(images)

        # [B, 256, 14, 14] -> [B, 196, 256]
        memory = features.flatten(2).transpose(1, 2)

        return memory + self.visual_pos

    def decode_tokens(self, memory, token_ids):
        seq_len = token_ids.size(1)

        if seq_len > self.max_len:
            raise ValueError("Caption exceeds max_len")

        positions = torch.arange(
            seq_len,
            device=token_ids.device,
        )

        target = (
            self.token_embedding(token_ids)
            + self.text_pos(positions)
        )

        # A token cannot attend to future caption tokens.
        causal_mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                dtype=torch.bool,
                device=token_ids.device,
            ),
            diagonal=1,
        )

        padding_mask = token_ids.eq(PAD_ID)

        hidden = self.decoder(
            tgt=target,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask,
        )

        return self.output(self.norm(hidden))

    def forward(self, images, token_ids):
        memory = self.encode_images(images)
        return self.decode_tokens(memory, token_ids)

    @torch.no_grad()
    def generate(self, images):
        """Batch greedy decoding without ground-truth captions."""
        memory = self.encode_images(images)

        batch_size = images.size(0)

        generated = torch.full(
            (batch_size, 1),
            BOS_ID,
            dtype=torch.long,
            device=images.device,
        )

        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=images.device,
        )

        for _ in range(self.max_len - 1):
            logits = self.decode_tokens(memory, generated)

            next_token = logits[:, -1].argmax(dim=-1)

            next_token = torch.where(
                finished,
                torch.full_like(next_token, EOS_ID),
                next_token,
            )

            generated = torch.cat(
                [generated, next_token.unsqueeze(1)],
                dim=1,
            )

            finished |= next_token.eq(EOS_ID)

            if finished.all().item():
                break

        return generated[:, 1:].cpu().tolist()
