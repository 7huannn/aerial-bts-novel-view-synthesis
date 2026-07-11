from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from aerial_bts_nvs.common.metrics_v2 import image_metrics, mean_metrics


class ResidualRestorer(nn.Module):
    def __init__(self, width: int = 32, residual_limit: float = 0.08):
        super().__init__()
        self.residual_limit = residual_limit
        self.body = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(width, 3, 3, padding=1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return torch.clamp(image + self.residual_limit * torch.tanh(self.body(image)), 0.0, 1.0)


def load_pairs(manifest_path: Path, render_dir: Path) -> list[dict]:
    manifest = json.loads(manifest_path.read_text())
    scene_dir = manifest_path.parent
    pairs = []
    for target in sorted(manifest.get("target_views", []), key=lambda item: item["frame_id"]):
        if not target.get("gt_image"):
            continue
        render = np.array(Image.open(render_dir / target["image_name"]).convert("RGB"), copy=True)
        gt = np.array(Image.open((scene_dir / target["gt_image"]).resolve()).convert("RGB"), copy=True)
        if render.shape != gt.shape:
            raise ValueError(f"shape mismatch for {target['frame_id']}: {render.shape} vs {gt.shape}")
        error = np.mean(np.abs(render.astype(np.float32) - gt.astype(np.float32)), axis=2)
        hard = np.argwhere(error >= np.percentile(error, 80))
        pairs.append({"frame_id": target["frame_id"], "image_name": target["image_name"], "render": render, "gt": gt, "hard": hard})
    return pairs


def sample_batch(pairs: list[dict], batch_size: int, patch_size: int, rng: random.Random) -> tuple[torch.Tensor, torch.Tensor]:
    inputs, targets = [], []
    for _ in range(batch_size):
        pair = rng.choice(pairs)
        height, width = pair["render"].shape[:2]
        if rng.random() < 0.7:
            center_y, center_x = pair["hard"][rng.randrange(len(pair["hard"]))]
            y = int(np.clip(center_y - patch_size // 2, 0, height - patch_size))
            x = int(np.clip(center_x - patch_size // 2, 0, width - patch_size))
        else:
            y, x = rng.randrange(height - patch_size + 1), rng.randrange(width - patch_size + 1)
        render = pair["render"][y : y + patch_size, x : x + patch_size]
        gt = pair["gt"][y : y + patch_size, x : x + patch_size]
        if rng.random() < 0.5:
            render, gt = render[:, ::-1], gt[:, ::-1]
        if rng.random() < 0.5:
            render, gt = render[::-1], gt[::-1]
        inputs.append(np.ascontiguousarray(render.transpose(2, 0, 1)))
        targets.append(np.ascontiguousarray(gt.transpose(2, 0, 1)))
    return torch.from_numpy(np.stack(inputs)).float() / 255.0, torch.from_numpy(np.stack(targets)).float() / 255.0


def edge_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx = F.l1_loss(prediction[..., 1:] - prediction[..., :-1], target[..., 1:] - target[..., :-1])
    dy = F.l1_loss(prediction[..., 1:, :] - prediction[..., :-1, :], target[..., 1:, :] - target[..., :-1, :])
    return dx + dy


def ssim_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    c1, c2 = 0.01**2, 0.03**2
    mu_x = F.avg_pool2d(prediction, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(target, 11, stride=1, padding=5)
    var_x = F.avg_pool2d(prediction * prediction, 11, stride=1, padding=5) - mu_x * mu_x
    var_y = F.avg_pool2d(target * target, 11, stride=1, padding=5) - mu_y * mu_y
    cov = F.avg_pool2d(prediction * target, 11, stride=1, padding=5) - mu_x * mu_y
    score = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2))
    return 1.0 - score.mean()


@torch.no_grad()
def evaluate(model: nn.Module, pairs: list[dict], device: torch.device, output_dir: Path | None = None) -> tuple[dict, dict]:
    baseline, restored = [], []
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for pair in pairs:
        image = torch.from_numpy(pair["render"].transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
        prediction = (model(image)[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        baseline.append(image_metrics(pair["gt"], pair["render"]))
        restored.append(image_metrics(pair["gt"], prediction))
        if output_dir:
            Image.fromarray(prediction).save(output_dir / f"{pair['frame_id']}.png")
    return mean_metrics(baseline), mean_metrics(restored)


def self_check() -> None:
    model = ResidualRestorer()
    image = torch.rand(1, 3, 16, 16)
    assert torch.equal(model(image), image)
    print("residual restorer identity self-check: ok")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a bounded residual restorer on public Splatfacto target pairs")
    parser.add_argument("--manifest")
    parser.add_argument("--render-dir")
    parser.add_argument("--output")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if not all((args.manifest, args.render_dir, args.output)):
        parser.error("--manifest, --render-dir and --output are required")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = load_pairs(Path(args.manifest).resolve(), Path(args.render_dir).resolve())
    train = [pair for index, pair in enumerate(pairs) if index % 5 != 0]
    validation = [pair for index, pair in enumerate(pairs) if index % 5 == 0]
    model = ResidualRestorer().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    best_psnr, history = -1.0, []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for _ in range(args.steps_per_epoch):
            image, gt = sample_batch(train, args.batch_size, args.patch_size, rng)
            image, gt = image.to(device), gt.to(device)
            prediction = model(image)
            loss = F.l1_loss(prediction, gt) + 0.2 * ssim_loss(prediction, gt) + 0.05 * edge_loss(prediction, gt)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        baseline, restored = evaluate(model, validation, device)
        row = {"epoch": epoch + 1, "loss": float(np.mean(losses)), "baseline": baseline, "restored": restored}
        history.append(row)
        print(json.dumps(row), flush=True)
        if restored["psnr"] > best_psnr:
            best_psnr = restored["psnr"]
            torch.save({"model": model.state_dict(), "epoch": epoch + 1}, output / "best.pt")
    checkpoint = torch.load(output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    baseline, restored = evaluate(model, validation, device, output / "validation")
    report = {
        "train_count": len(train),
        "validation_count": len(validation),
        "best_epoch": checkpoint["epoch"],
        "baseline": baseline,
        "restored": restored,
        "psnr_delta": restored["psnr"] - baseline["psnr"],
        "ssim_delta": restored["ssim"] - baseline["ssim"],
        "gate": "pass" if restored["psnr"] >= baseline["psnr"] + 0.1 and restored["ssim"] >= baseline["ssim"] else "stop",
        "history": history,
    }
    (output / "residual_restorer_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("best_epoch", "baseline", "restored", "psnr_delta", "ssim_delta", "gate")}, indent=2))


if __name__ == "__main__":
    main()
