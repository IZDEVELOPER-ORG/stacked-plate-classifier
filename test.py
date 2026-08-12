import os
import csv
import yaml
import fire
import pandas as pd
from os import PathLike
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageOps, ImageDraw, ImageFont
from tqdm import tqdm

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


def load_model(MODEL_PATH):
    model = models.mobilenet_v2(weights=None)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, 1)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def draw_result_on_image(original_img, pred_str, true_str, prob):
    """
        Add a colored banner with comparison text to the bottom of the image.
        Green banner if predicted correctly, red if incorrect.
    """
    w, h = original_img.size
    margin = 40 
    
    new_img = Image.new("RGB", (w, h + margin), (255, 255, 255))
    new_img.paste(original_img, (0, 0))
    
    draw = ImageDraw.Draw(new_img)
    is_correct = (pred_str == true_str)
    
    bg_color = (0, 150, 0) if is_correct else (200, 0, 0)
    draw.rectangle([0, h, w, h + margin], fill=bg_color)
    
    text = f"Pred: {pred_str} ({prob:.2f}) | True: {true_str}"
    
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except IOError:
        font = ImageFont.load_default()
        
    draw.text((10, h + 10), text, fill=(255, 255, 255), font=font)
    return new_img


def load_test_data_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    image_data = []
    
    for _, row in df.iterrows():
        path = row["saved_path"]
        is_stacked = row["is_stacked"]
        
        image_data.append({
            "path": path,
            "filename": os.path.basename(path),
            "true_label_str": "stacked" if is_stacked else "not_stacked",
            "true_label_int": 1 if is_stacked else 0
        })
    return image_data


def main(
    cfg_name: PathLike
):
    CFG_ROOT = Path.cwd() / "configs"
    CFG_NAME = cfg_name
    print("-----------------------------------------------------------------")
    print(CFG_NAME, CFG_ROOT)
    print("-----------------------------------------------------------------") 
    cfg = yaml.safe_load(open(CFG_ROOT / CFG_NAME))
    TEST_CSV_PATH = Path(cfg["TEST_CSV_PATH"])
    MODEL_PATH = Path(cfg["MODEL_PATH"])
    THRESHOLD = cfg["THRESHOLD"]
    OUTPUT_DIR = Path(cfg["EVAL_OUTPUT_DIR"])
    CSV_REPORT = OUTPUT_DIR / "predictions.csv"
    EVAL_REPORT = OUTPUT_DIR / "evaluation.csv"

    transform = transforms.Compose([
        SquarePad(fill=128),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "correct").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "incorrect").mkdir(parents=True, exist_ok=True)

    model = load_model(MODEL_PATH)
    print(f"Model loaded. Testing on file {TEST_CSV_PATH} with threshold {THRESHOLD}...")

    image_data = load_test_data_from_csv(TEST_CSV_PATH)
    print(f"Total test images found: {len(image_data)}")

    results = []
    correct_count = 0
    tp = 0; fp = 0; tn = 0; fn = 0 

    with torch.no_grad():
        for item in tqdm(image_data, desc="Testing"):
            try:
                img = Image.open(item["path"]).convert("RGB")
                tensor = transform(img).unsqueeze(0).to(DEVICE)
                
                output = model(tensor)
                prob = torch.sigmoid(output).item()
                
                pred_int = 1 if prob >= THRESHOLD else 0
                pred_str = "stacked" if pred_int == 1 else "not_stacked"
                is_correct = (pred_str == item["true_label_str"])
                
                if is_correct: correct_count += 1
                
                if pred_int == 1 and item["true_label_int"] == 1: tp += 1
                elif pred_int == 1 and item["true_label_int"] == 0: fp += 1
                elif pred_int == 0 and item["true_label_int"] == 0: tn += 1
                elif pred_int == 0 and item["true_label_int"] == 1: fn += 1

                result_img = draw_result_on_image(img, pred_str, item["true_label_str"], prob)
                
                subfolder = "correct" if is_correct else "incorrect"
                save_path = os.path.join(OUTPUT_DIR, subfolder, f"{prob:.2f}_{item['filename']}")
                result_img.save(save_path)
                
                results.append([
                    item["path"], 
                    item["true_label_str"], 
                    pred_str, 
                    prob, 
                    is_correct
                ])

            except Exception as e:
                print(f"Error while processing file {item['path']}: {e}")

    # ==================== Save predictions per image ====================
    with open(CSV_REPORT, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "true_label", "predicted_label", "probability", "is_correct"])
        writer.writerows(results)

    total_images = len(image_data)
    accuracy = correct_count / total_images if total_images > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    # ==================== Save evaluation summary (evaluation.csv) ====================
    eval_summary = [{
        "total_images": total_images,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "correct_predictions": correct_count,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "conf_threshold": THRESHOLD
    }]

    eval_df = pd.DataFrame(eval_summary)
    eval_df.to_csv(EVAL_REPORT, index=False, encoding="utf-8")

    print("\n" + "=" * 50)
    print(f"Evaluation (Conf_Threshold = {THRESHOLD})")
    print("=" * 50)
    print(f"Total images: {total_images}")
    print(f"Accuracy: {accuracy * 100:.2f}% ({correct_count}/{total_images})")
    print("-" * 50)
    print(f"TP (Нашли Stacked правильно):     {tp}")
    print(f"TN (Нашли Not Stacked правильно): {tn}")
    print(f"FP (Ложно приняли за Stacked):    {fp}")
    print(f"FN (Пропустили Stacked):          {fn}")
    print("-" * 50)
    print(f"Images save dir: {OUTPUT_DIR}")
    print(f"    -> Correct folder '{OUTPUT_DIR}/correct'")
    print(f"    -> Incorrect folder '{OUTPUT_DIR}/incorrect'")
    print(f"Saved Predictions CSV: {CSV_REPORT}")
    print(f"Saved Evaluation CSV:  {EVAL_REPORT}")


if __name__ == "__main__":
    fire.Fire(main)