from pathlib import Path
import pandas as pd
from tqdm import tqdm
from os import PathLike
import yaml
import fire
import copy
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image, ImageOps
from datetime import datetime

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==================== Square padding ====================
class SquarePad:
    def __init__(self, fill=128):
        self.fill = fill

    def __call__(self, image):
        w, h = image.size
        max_wh = max(w, h)
        hp = int((max_wh - w) / 2)
        vp = int((max_wh - h) / 2)
        padding = (hp, vp, hp, vp)
        return ImageOps.expand(image, padding, fill=self.fill)


# ==================== Custom PyTorch Dataset ====================
class LicensePlateDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32)


def load_data_from_csv(csv_path):
    """Read image paths and labels from a CSV file."""
    df = pd.read_csv(csv_path)
    paths = []
    labels = []
    
    for _, row in df.iterrows():
        paths.append(row["saved_path"])
        # Convert boolean is_stacked to 1 or 0
        labels.append(1 if row["is_stacked"] else 0)
        
    return paths, labels


def train(DATA_DIR, 
          data_transforms, 
          BATCH_SIZE,
          LEARNING_RATE,
          NUM_EPOCHS,
          MODEL_SAVE_PATH
        ):
    print(f"Using device: {DEVICE}")

    train_csv = DATA_DIR / "train.csv"
    val_csv = DATA_DIR / "val.csv"
    
    train_paths, train_labels = load_data_from_csv(train_csv)
    val_paths, val_labels = load_data_from_csv(val_csv)

    image_datasets = {
        "train": LicensePlateDataset(train_paths, train_labels, transform=data_transforms["train"]),
        "val": LicensePlateDataset(val_paths, val_labels, transform=data_transforms["val"])
    }

    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=(x == "train"), num_workers=0)
        for x in ["train", "val"]
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ["train", "val"]}
    print(f"Train set size: {dataset_sizes['train']}, Val set size: {dataset_sizes['val']}\n")

    # ==================== MobileNetV2 initialization ====================
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    for param in model.parameters():
        param.requires_grad = False

    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 1)
    model = model.to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.classifier.parameters(), lr=LEARNING_RATE)

    # ==================== Train ====================
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    total_start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        epoch_start_time = time.time()
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print("-" * 40)

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            pbar = tqdm(dataloaders[phase], desc=f"  {phase.capitalize():<5}", leave=False)

            for inputs, labels in pbar:
                inputs = inputs.to(DEVICE)
                labels = labels.unsqueeze(1).to(DEVICE)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    preds = (torch.sigmoid(outputs) > 0.5).float()

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f"  {phase.capitalize():<5} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                torch.save(model.state_dict(), MODEL_SAVE_PATH / f"mobilenet_v2_{current_time}_acc_{best_acc:.3f}.pth")
                print(f"  >>> New best accuracy {best_acc:.4f}! Model saved to disk.")

        epoch_elapsed = time.time() - epoch_start_time
        mins, secs = divmod(epoch_elapsed, 60)
        print(f"  Epoch time: {int(mins)}m {secs:.1f}s\n")

    total_elapsed = time.time() - total_start_time
    t_mins, t_secs = divmod(total_elapsed, 60)

    print("=" * 40)
    print(f"Training completed in: {int(t_mins)}m {t_secs:.1f}s")
    print(f"Best validation accuracy: {best_acc:.4f}")


def main(
    cfg_name:PathLike
):
    CFG_ROOT = Path.cwd() / "configs"
    CFG_NAME = cfg_name
    print("-----------------------------------------------------------------")
    print(CFG_NAME, CFG_ROOT)
    print("-----------------------------------------------------------------") 
    cfg = yaml.safe_load(open(CFG_ROOT / CFG_NAME))
    PROJECTS = cfg["projects"]
    DATA_DIR = Path(cfg["OUTPUT_DIR"])
    MODEL_SAVE_PATH = Path(cfg["MODEL_SAVE_PATH"])
    batch_size = cfg["BATCH_SIZE"]
    n_epochs = cfg["NUM_EPOCHS"]
    lr = cfg["LEARNING_RATE"]

    print(PROJECTS)
    print("DATA DIR:", DATA_DIR)
    print("-----------------------------------------------------------------")
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    MODEL_SAVE_PATH.mkdir(parents=True, exist_ok=True)
    
    data_transforms = {
        "train": transforms.Compose([
            SquarePad(fill=128),
            transforms.Resize((224, 224)),
            transforms.RandomRotation(5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        "val": transforms.Compose([
            SquarePad(fill=128),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    train(DATA_DIR, data_transforms, batch_size, lr, n_epochs, MODEL_SAVE_PATH)

    

if __name__ == "__main__":
    fire.Fire(main)
