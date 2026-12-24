"""Two-stage from-scratch training for LegacyVideoCore.

Requires: torch, numpy, opencv-python-headless, Pillow.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from model import LegacyVideoCore
from tokenizer import ByteBPETokenizer

FRAMES, WIDTH, HEIGHT, MAX_REFS, TOKENS = 60, 256, 144, 5, 128


class ClipDataset(Dataset):
    def __init__(self, manifest: Path, root: Path, tokenizer: ByteBPETokenizer):
        self.root = root
        self.tokenizer = tokenizer
        self.records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not self.records:
            raise ValueError("Dataset manifest is empty.")

    def __len__(self):
        return len(self.records)

    def _load_video(self, path: Path) -> torch.Tensor:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if count < 2:
                raise RuntimeError(f"Video has too few frames: {path}")
            indices = np.linspace(0, count - 1, FRAMES).round().astype(np.int64)
            sampled = []
            last_index = -1
            last_frame = None
            for index in indices:
                if int(index) != last_index:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"Could not decode frame {index} from {path}")
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                    last_frame = frame
                    last_index = int(index)
                sampled.append(last_frame.copy())
            array = np.stack(sampled).astype(np.float32) / 127.5 - 1.0
            return torch.from_numpy(array).permute(3, 0, 1, 2).contiguous()
        finally:
            capture.release()

    def _load_references(self, record: dict) -> tuple[torch.Tensor, torch.Tensor]:
        paths = record.get("references") or []
        if not paths:
            raise ValueError("Every training row needs at least one reference image.")
        if len(paths) > MAX_REFS:
            raise ValueError(f"At most {MAX_REFS} reference images are supported.")
        images, mask = [], []
        for relative in paths:
            with Image.open(self.root / relative) as image:
                image = image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
                array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
                images.append(torch.from_numpy(array).permute(2, 0, 1).contiguous())
            mask.append(True)
        while len(images) < MAX_REFS:
            images.append(torch.zeros(3, HEIGHT, WIDTH))
            mask.append(False)
        return torch.stack(images), torch.tensor(mask, dtype=torch.bool)

    def __getitem__(self, index):
        record = self.records[index]
        video = self._load_video(self.root / record["video"])
        references, reference_mask = self._load_references(record)
        tokens = self.tokenizer.encode(record["caption"], max_tokens=TOKENS)
        tokens = tokens + [0] * (TOKENS - len(tokens))
        return video, references, reference_mask, torch.tensor(tokens, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("autoencoder", "denoiser"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("legacy-video-core.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    dataset = ClipDataset(args.manifest, args.root, tokenizer)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LegacyVideoCore(vocab_size=tokenizer.vocab_size).to(device)

    if args.stage == "denoiser":
        if not args.checkpoint.is_file():
            raise FileNotFoundError("Denoiser training requires a trained autoencoder checkpoint.")
        state = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        for parameter in model.autoencoder.parameters():
            parameter.requires_grad_(False)
        trainable = [p for p in model.parameters() if p.requires_grad]
    else:
        trainable = list(model.autoencoder.parameters())

    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.01)
    model.train()
    if args.stage == "denoiser":
        model.autoencoder.eval()

    for epoch in range(args.epochs):
        total = 0.0
        for step, (video, refs, ref_mask, tokens) in enumerate(loader, start=1):
            video = video.to(device, non_blocking=True)
            refs = refs.to(device, non_blocking=True)
            ref_mask = ref_mask.to(device, non_blocking=True)
            tokens = tokens.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if args.stage == "autoencoder":
                mean, logvar = model.autoencoder.encode(video, sample=False)
                reconstruction = model.autoencoder.decode(mean)
                reconstruction_loss = F.l1_loss(reconstruction, video)
                kl_loss = -0.5 * (1.0 + logvar - mean.square() - logvar.exp()).mean()
                loss = reconstruction_loss + 1e-5 * kl_loss
            else:
                with torch.no_grad():
                    latent, _ = model.autoencoder.encode(video, sample=False)
                noise = torch.randn_like(latent)
                timestep = torch.rand(video.shape[0], device=device)
                alpha = torch.sqrt(1.0 - timestep).view(-1, 1, 1, 1, 1)
                sigma = torch.sqrt(timestep).view(-1, 1, 1, 1, 1)
                noisy = alpha * latent + sigma * noise
                predicted = model.predict_noise(noisy, timestep, tokens, refs, ref_mask)
                loss = F.mse_loss(predicted, noise)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total += float(loss.detach())
            if step % 20 == 0:
                print(f"epoch={epoch + 1} step={step} loss={float(loss.detach()):.6f}")

        average = total / max(1, len(loader))
        print(f"epoch={epoch + 1} average_loss={average:.6f}")
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "stage": args.stage,
                    "epoch": epoch + 1, "vocab_size": tokenizer.vocab_size},
                   args.checkpoint)


if __name__ == "__main__":
    main()
