from datetime import datetime
from os import PathLike
from pathlib import Path
import sys
import time
import math
import fire
from PIL import Image, ImageOps
import pandas as pd
import psutil
from tqdm import tqdm
import yaml

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms.functional as F

torchvision.disable_beta_transforms_warning()
import torchvision.transforms.v2 as T
from models.architectures import get_model
# from torchvision import models


DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def pad_and_resize(
    img: Image.Image, target_size=(256, 128), fill=128
) -> Image.Image:
    """Adaptive padding and resizing to a rectangular target_size (Width, Height)."""
    target_w, target_h = target_size
    target_ar = target_w / target_h

    w, h = img.size
    img_ar = w / h

    if img_ar > target_ar:
        new_w = w
        new_h = int(w / target_ar)
    else:
        new_h = h
        new_w = int(h * target_ar)

    hp = (new_w - w) // 2
    vp = (new_h - h) // 2
    padding = (hp, vp, new_w - w - hp, new_h - h - vp)

    padded_img = ImageOps.expand(img, padding, fill=fill)
    return padded_img.resize((target_w, target_h), Image.BILINEAR)


class RAMLicensePlateDataset(Dataset):
    def __init__(
        self, image_paths, labels, target_size=(256, 128), min_free_ram_gb=6.0
    ):
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.images = []

        free_ram_gb = psutil.virtual_memory().available / (1024**3)
        print(
            f"Available RAM: {free_ram_gb:.2f} GB (minimum required: ~{min_free_ram_gb:.1f} GB)"
        )

        if free_ram_gb < min_free_ram_gb:
            print("\ERROR: Insufficient RAM!")
            sys.exit(1)

        for path in tqdm(image_paths, desc="Caching to RAM", leave=False):
            with Image.open(path).convert("RGB") as img:
                resized_img = pad_and_resize(img, target_size=target_size)
                self.images.append(F.pil_to_tensor(resized_img))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


def load_data_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    paths = df["saved_path"].tolist()
    labels = [1 if is_st else 0 for is_st in df["is_stacked"]]
    return paths, labels


def train(
    DATA_DIR,
    data_transforms,
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    MODEL_SAVE_PATH,
    TARGET_SIZE,
    MODEL_TYPE,
):
    print(f"Using device: {DEVICE}")

    train_csv = DATA_DIR / "train.csv"
    val_csv = DATA_DIR / "val.csv"

    train_paths, train_labels = load_data_from_csv(train_csv)
    val_paths, val_labels = load_data_from_csv(val_csv)

    num_stacked = sum(train_labels)
    num_not_stacked = len(train_labels) - num_stacked

    print("\n" + "=" * 40)
    print("TRAIN SET")
    print("=" * 40)
    print(f" not_stacked (0): {num_not_stacked}")
    print(f" stacked     (1): {num_stacked}")

    if num_stacked > 0:
        pos_weight_val = num_not_stacked / num_stacked
        print(f" Calculated pos_weight: {pos_weight_val:.4f}")
        pos_weight = torch.tensor([pos_weight_val], device=DEVICE)
    else:
        pos_weight = torch.tensor([1.0], device=DEVICE)
    print("=" * 40 + "\n")

    print("Loading data into RAM...")
    image_datasets = {
        "train": RAMLicensePlateDataset(
            train_paths, train_labels, target_size=TARGET_SIZE
        ),
        "val": RAMLicensePlateDataset(
            val_paths, val_labels, target_size=TARGET_SIZE
        ),
    }

    dataloaders = {
        x: DataLoader(
            image_datasets[x],
            batch_size=BATCH_SIZE,
            shuffle=(x == "train"),
            num_workers=0,
            pin_memory=(DEVICE.type == "cuda"),
        )
        for x in ["train", "val"]
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ["train", "val"]}
    print(f"Train set size: {dataset_sizes['train']}, Val set size: {dataset_sizes['val']}\n")

    model = get_model(MODEL_TYPE)
    model = model.to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    optimizer = optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.05
    )

    WARMUP_EPOCHS = min(3, NUM_EPOCHS // 2)

    def lr_lambda(epoch: int):
        # Warmup
        if epoch < WARMUP_EPOCHS:
            return 0.01 + 0.99 * (epoch / max(1, WARMUP_EPOCHS))
        
        progress = (epoch - WARMUP_EPOCHS) / max(1, NUM_EPOCHS - WARMUP_EPOCHS)
        eta_ratio = 1e-6 / LEARNING_RATE
        return eta_ratio + 0.5 * (1.0 - eta_ratio) * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    use_amp = DEVICE.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_acc = 0.0
    total_start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        epoch_start_time = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS} | LR: {current_lr:.6f}")
        print("-" * 40)

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            pbar = tqdm(
                dataloaders[phase], desc=f" {phase.capitalize():<5}", leave=False
            )
            for inputs, labels in pbar:
                inputs = inputs.to(DEVICE, non_blocking=True)
                labels = labels.unsqueeze(1).to(DEVICE, non_blocking=True)

                inputs = data_transforms[phase](inputs)

                optimizer.zero_grad()

                try:
                    with torch.set_grad_enabled(phase == "train"):
                        with torch.cuda.amp.autocast(enabled=use_amp):
                            outputs = model(inputs)
                            loss = criterion(outputs, labels)

                        preds = (torch.sigmoid(outputs) > 0.5).float()

                        if phase == "train":
                            scaler.scale(loss).backward()
                            scaler.step(optimizer)
                            scaler.update()

                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        print(
                            "\nOOM ERROR: Out of VRAM!"
                        )
                        torch.cuda.empty_cache()
                        sys.exit(1)
                    else:
                        raise e

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            print(
                f" {phase.capitalize():<5} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}"
            )

            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                save_path = (
                    MODEL_SAVE_PATH
                    / f"{MODEL_TYPE}_{current_time}_acc_{best_acc:.3f}.pth"
                )
                torch.save(model.state_dict(), save_path)
                print(
                    f" >>> New best accuracy {best_acc:.4f}! Model saved to disk."
                )

        scheduler.step()

        epoch_elapsed = time.time() - epoch_start_time
        mins, secs = divmod(epoch_elapsed, 60)
        print(f" Epoch time: {int(mins)}m {secs:.1f}s\n")

    total_elapsed = time.time() - total_start_time
    t_mins, t_secs = divmod(total_elapsed, 60)
    print("=" * 40)
    print(f"Training completed in: {int(t_mins)}m {t_secs:.1f}s")
    print(f"Best validation accuracy: {best_acc:.4f}")


def main(cfg_name: PathLike):
    CFG_ROOT = Path.cwd() / "configs"
    CFG_NAME = cfg_name
    print("-----------------------------------------------------------------")
    print(CFG_NAME, CFG_ROOT)
    print("-----------------------------------------------------------------")
    cfg = yaml.safe_load(open(CFG_ROOT / CFG_NAME))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    PROJECTS = cfg["projects"]
    DATA_DIR = Path(cfg["OUTPUT_DIR"])
    MODEL_TYPE = cfg.get("MODEL_TYPE", "mobilenet_v2")
    MODEL_SAVE_PATH = Path(cfg["MODEL_SAVE_PATH"]) / timestamp
    batch_size = cfg["BATCH_SIZE"]
    n_epochs = cfg["NUM_EPOCHS"]
    lr = cfg["LEARNING_RATE"]

    img_width = cfg["IMAGE_WIDTH"]
    img_height = cfg["IMAGE_HEIGHT"]
    target_size = (img_width, img_height)

    print(PROJECTS)
    print("DATA DIR:", DATA_DIR)
    print(f"IMAGE SIZE (WxH): {img_width}x{img_height}")
    print("-----------------------------------------------------------------")
    print(f"MODEL TYPE: {MODEL_TYPE}")

    MODEL_SAVE_PATH.mkdir(parents=True, exist_ok=True)

    data_transforms = {
        "train": T.Compose(
            [
                T.RandomRotation(degrees=5),
                T.ColorJitter(brightness=0.2, contrast=0.2),
                T.ConvertImageDtype(torch.float32),
                T.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        ).to(DEVICE),
        "val": T.Compose(
            [
                T.ConvertImageDtype(torch.float32),
                T.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        ).to(DEVICE),
    }

    train(
        DATA_DIR,
        data_transforms,
        batch_size,
        lr,
        n_epochs,
        MODEL_SAVE_PATH,
        target_size,
        MODEL_TYPE,
    )


if __name__ == "__main__":
    fire.Fire(main)
