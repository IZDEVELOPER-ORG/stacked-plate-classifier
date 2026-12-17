import csv
import os
from pathlib import Path
from os import PathLike
import fire
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from tqdm import tqdm
import yaml

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.functional as F

torchvision.disable_beta_transforms_warning()
import torchvision.transforms.v2 as T
from models.architectures import get_model


DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def pad_and_resize(
    img: Image.Image, target_size=(256, 128), fill=128
) -> Image.Image:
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


def load_model(model_path: Path, model_type: str = "mobilenet_v2"):
    """Initializes the specified architecture and loads weights from the PTH file."""
    model = get_model(model_type)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def draw_result_on_image(original_img, pred_str, true_str, prob):
    w, h = original_img.size
    margin = 40

    new_img = Image.new("RGB", (w, h + margin), (255, 255, 255))
    new_img.paste(original_img, (0, 0))

    draw = ImageDraw.Draw(new_img)
    is_correct = pred_str == true_str

    bg_color = (0, 150, 0) if is_correct else (200, 0, 0)
    draw.rectangle([0, h, w, h + margin], fill=bg_color)

    text = f"Pred: {pred_str} ({prob:.2f}) | True: {true_str}"

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except IOError:
        font = ImageFont.load_default()

    draw.text((10, h + 10), text, fill=(255, 255, 255), font=font)
    return new_img


def stream_test_data_from_csv(csv_path):
    """Потоковое чтение CSV файла через chunksize, чтобы не забивать RAM."""
    df_chunk = pd.read_csv(csv_path, chunksize=1)
    for chunk in df_chunk:
        row = chunk.iloc[0]
        path = row["saved_path"]
        is_stacked = row["is_stacked"]

        yield {
            "image_id": row["Image Id"],
            "event_id": row["Event Id"],
            "project_id": row["project_id"],
            "lp_number": row["LP Number"],
            "lp_state": row["LP State"],
            "path": path,
            "filename": os.path.basename(path),
            "true_label_str": "stacked" if is_stacked else "not_stacked",
            "true_label_int": 1 if is_stacked else 0,
        }


def get_project_id_and_total_count(csv_path):
    """Быстрое считывание project_id и общего количества строк без полной загрузки в память."""
    df_head = pd.read_csv(csv_path, nrows=1)
    project_id = df_head["project_id"].iloc[0]
    
    # Считаем количество строк для красивого индикатора tqdm
    with open(csv_path, mode="r", encoding="utf-8") as f:
        total_rows = sum(1 for _ in f) - 1
        
    return project_id, total_rows


def main(cfg_name: PathLike):
    CFG_ROOT = Path.cwd() / "configs"
    CFG_NAME = cfg_name
    print("-----------------------------------------------------------------")
    print(CFG_NAME, CFG_ROOT)
    print("-----------------------------------------------------------------")
    cfg = yaml.safe_load(open(CFG_ROOT / CFG_NAME))

    TEST_CSV_PATH = Path(cfg["TEST_CSV_PATH"])
    MODEL_PATH = Path(cfg["MODEL_PATH"])
    MODEL_TYPE = cfg.get("MODEL_TYPE", "mobilenet_v2")
    THRESHOLD = cfg["THRESHOLD"]
    batch_size = int(cfg.get("BATCH_SIZE", 64))
    if batch_size < 1:
        raise ValueError(f"BATCH_SIZE must be at least 1, got {batch_size}")
    OUTPUT_DIR = Path(cfg["EVAL_OUTPUT_DIR"])
    CSV_REPORT = OUTPUT_DIR / "predictions.csv"
    EVAL_REPORT = OUTPUT_DIR / "evaluation.csv"

    img_width = cfg["IMAGE_WIDTH"]
    img_height = cfg["IMAGE_HEIGHT"]
    target_size = (img_width, img_height)

    transform = T.Compose(
        [
            T.ConvertImageDtype(torch.float32),
            T.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    ).to(DEVICE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "correct").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "incorrect").mkdir(parents=True, exist_ok=True)

    model = load_model(MODEL_PATH, model_type=MODEL_TYPE)
    print(
        f"Model [{MODEL_TYPE}] loaded. Testing on {TEST_CSV_PATH} | "
        f"Threshold: {THRESHOLD} | Batch size: {batch_size} | "
        f"Image Size: {img_width}x{img_height}"
    )

    project_id, total_images = get_project_id_and_total_count(TEST_CSV_PATH)
    RT_REPORT = OUTPUT_DIR / f"rt_{project_id}.txt"
    print(f"Total test images found: {total_images} | Project ID: {project_id}")

    correct_count = 0
    tp = fp = tn = fn = 0

    # Открываем оба итоговых файла на запись
    with open(CSV_REPORT, mode="w", newline="", encoding="utf-8") as f_pred, \
         open(RT_REPORT, mode="w", newline="", encoding="utf-8") as f_rt:

        writer_pred = csv.writer(f_pred)
        writer_rt = csv.writer(f_rt)

        # Заголовки файлов
        writer_pred.writerow([
            "image_id",
            "event_id",
            "path",
            "true_label",
            "predicted_label",
            "probability",
            "is_correct",
        ])
        writer_rt.writerow([
            "Event Id",
            "Lpr",
            "Lpr Confidence",
            "State",
            "State Confidence",
            "PlateType",
            "PlateType Confidence",
        ])

        pending = []

        def score_item(item, img, prob):
            nonlocal correct_count, tp, tn, fp, fn

            pred_int = 1 if prob >= THRESHOLD else 0
            pred_str = "stacked" if pred_int == 1 else "not_stacked"
            is_correct = pred_str == item["true_label_str"]

            if is_correct:
                correct_count += 1

            if pred_int == 1 and item["true_label_int"] == 1:
                tp += 1
            elif pred_int == 1 and item["true_label_int"] == 0:
                fp += 1
            elif pred_int == 0 and item["true_label_int"] == 0:
                tn += 1
            elif pred_int == 0 and item["true_label_int"] == 1:
                fn += 1

            result_img = draw_result_on_image(
                img, pred_str, item["true_label_str"], prob
            )

            subfolder = "correct" if is_correct else "incorrect"
            save_path = os.path.join(
                OUTPUT_DIR, subfolder, f"{prob:.2f}_{item['filename']}"
            )
            result_img.save(save_path)

            writer_pred.writerow([
                item["image_id"],
                item["event_id"],
                item["path"],
                item["true_label_str"],
                pred_str,
                prob,
                is_correct,
            ])

            writer_rt.writerow([
                item["event_id"],
                item["lp_number"],
                100,
                item["lp_state"],
                90.0,
                pred_str,
                round(prob * 100, 2),
            ])

        def flush_batch():
            if not pending:
                return
            try:
                batch = torch.stack([entry["tensor"] for entry in pending], dim=0)
                output = model(batch)
                probabilities = torch.sigmoid(output).detach().view(-1).cpu().tolist()
                if len(probabilities) != len(pending):
                    raise RuntimeError(
                        f"model returned {len(probabilities)} scores for {len(pending)} images"
                    )
            except Exception as e:
                print(f"Error while running a batch of {len(pending)}: {e}")
                pending.clear()
                return
            for entry, prob in zip(pending, probabilities):
                score_item(entry["item"], entry["img"], prob)
            pending.clear()

        with torch.no_grad():
            for item in tqdm(stream_test_data_from_csv(TEST_CSV_PATH), total=total_images, desc="Testing"):
                try:
                    img = Image.open(item["path"]).convert("RGB")
                    resized_img = pad_and_resize(img, target_size=target_size)
                    tensor_img = F.pil_to_tensor(resized_img)
                    tensor = transform(tensor_img).to(DEVICE)
                    pending.append({"item": item, "img": img, "tensor": tensor})
                except Exception as e:
                    print(f"Error while processing file {item['path']}: {e}")
                if len(pending) >= batch_size:
                    flush_batch()
            flush_batch()

    # ==================== Save summary ====================
    accuracy = correct_count / total_images if total_images > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    eval_summary = [
        {
            "model_type": MODEL_TYPE,
            "total_images": total_images,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "correct_predictions": correct_count,
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "conf_threshold": THRESHOLD,
        }
    ]

    eval_df = pd.DataFrame(eval_summary)
    eval_df.to_csv(EVAL_REPORT, index=False, encoding="utf-8")

    print("\n" + "=" * 50)
    print(f"Evaluation [{MODEL_TYPE}] (Conf_Threshold = {THRESHOLD})")
    print("=" * 50)
    print(f"Total images: {total_images}")
    print(f"Accuracy: {accuracy * 100:.2f}% ({correct_count}/{total_images})")
    print("-" * 50)
    print(f"TP (Correctly identified Stacked):     {tp}")
    print(f"TN (Correctly identified Not Stacked): {tn}")
    print(f"FP (Incorrectly classified as Stacked): {fp}")
    print(f"FN (Missed Stacked):                    {fn}")
    print("-" * 50)
    print(f"Saved Predictions CSV: {CSV_REPORT}")
    print(f"Saved RT Report TXT:   {RT_REPORT}")
    print(f"Saved Evaluation CSV:  {EVAL_REPORT}")


if __name__ == "__main__":
    fire.Fire(main)