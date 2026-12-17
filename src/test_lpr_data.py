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
import torchvision

torchvision.disable_beta_transforms_warning()

import torchvision.transforms.v2 as T
import torchvision.transforms.functional as F

from models.architectures import get_model


DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ================================================================
# Image preprocessing
# ================================================================

def pad_and_resize(
    img: Image.Image,
    target_size=(256, 128),
    fill=128,
) -> Image.Image:
    """
    Pad image to target aspect ratio and resize.

    Keeps the whole image without cropping.
    """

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

    return padded_img.resize((target_w, target_h),Image.BILINEAR)

# ================================================================
# Model
# ================================================================

def load_model(
    model_path: Path,
    model_type: str = "mobilenet_v2",
):
    """
    Initializes architecture and loads weights.
    """
    model = get_model(model_type)
    model.load_state_dict(torch.load(model_path,map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    return model

# ================================================================
# Visualization
# ================================================================

def draw_result_on_image(
    original_img,
    pred_str,
    true_str,
    prob,
):
    """
    Draw prediction information below the image.
    """

    w, h = original_img.size
    margin = 40

    new_img = Image.new("RGB", (w, h + margin), (255, 255, 255))
    new_img.paste(original_img,(0, 0))
    draw = ImageDraw.Draw(new_img)
    is_correct = pred_str == true_str
    bg_color = ((0, 150, 0) if is_correct else (200, 0, 0))
    draw.rectangle([0, h, w, h + margin], fill=bg_color)

    # Probability of the predicted class.
    predicted_confidence = (prob if pred_str == "stacked" else 1.0 - prob)

    text = (
        f"Pred: {pred_str} "
        f"({predicted_confidence:.2f}) | "
        f"True: {true_str}"
    )

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except IOError:
        font = ImageFont.load_default()

    draw.text(
        (10, h + 10),
        text,
        fill=(255, 255, 255),
        font=font,
    )

    return new_img


# ================================================================
# Ground truth
# ================================================================

def get_true_label(lp_number, stacked_symbol):
    """
    Determines stacked/not_stacked from LP Number.

    LP containing STACKED_SYMBOL -> stacked
    otherwise                   -> not_stacked
    """

    if pd.isna(lp_number):
        return 0

    lp_number = str(lp_number).strip()

    if not lp_number:
        return 0

    return 1 if stacked_symbol in lp_number else 0

# ================================================================
# CSV loading / joining
# ================================================================

def load_test_data(
    extracted_csv_path: Path,
    project_csv_path: Path,
    stacked_symbol: str,
):
    """
    Loads extracted.csv and <project>.csv and joins them by Image Id.

    extracted.csv:
        Image Id
        coordinates
        Plate Path

    project CSV:
        Image Id
        Event Id
        LP Number
        LP State
        ...

    The extracted CSV determines which images are tested.
    The project CSV provides metadata / ground truth.
    """

    print("=" * 50)
    print("Loading input CSV files...")
    print(f"Extracted CSV: {extracted_csv_path}")
    print(f"Project CSV:   {project_csv_path}")
    print("-" * 50)

    extracted_df = pd.read_csv(extracted_csv_path, dtype={"Image Id": str})
    extracted_dir = extracted_csv_path.parent

    def resolve_plate_path(value):
        path = Path(str(value))

        if path.is_absolute():
            return str(path)

        return str(extracted_dir / path)

    extracted_df["Plate Path"] = extracted_df["Plate Path"].apply(resolve_plate_path)

    project_df = pd.read_csv(project_csv_path, dtype={"Image Id": str})
    required_extracted_columns = {
        "Image Id",
        "Plate Path",
    }

    required_project_columns = {
        "Image Id",
        "Event Id",
        "LP Number",
        "LP State",
    }

    missing_extracted = (required_extracted_columns - set(extracted_df.columns))
    missing_project = (required_project_columns - set(project_df.columns))

    if missing_extracted:
        raise ValueError(
            "Missing columns in extracted.csv: "
            f"{sorted(missing_extracted)}"
        )

    if missing_project:
        raise ValueError(
            "Missing columns in project CSV: "
            f"{sorted(missing_project)}"
        )

    print(f"Extracted rows: {len(extracted_df)}")
    print(f"Project rows:   {len(project_df)}")

    extracted_df["Image Id"] = (extracted_df["Image Id"].astype(str).str.strip())
    project_df["Image Id"] = (project_df["Image Id"].astype(str).str.strip())

    project_df = project_df[
        [
            "Image Id",
            "Event Id",
            "LP Number",
            "LP State",
        ]
    ].copy()

    duplicate_count = (project_df["Image Id"].duplicated().sum())

    if duplicate_count > 0:
        print(f"WARNING: project CSV contains {duplicate_count} duplicate Image Id values.")
        print("Keeping the first occurrence for each Image Id.")
        project_df = project_df.drop_duplicates(subset=["Image Id"], keep="first")

    test_df = extracted_df.merge(
        project_df,
        on="Image Id",
        how="left",
        validate="many_to_one",
    )

    # # --------------------------------------------------------------------
    # print("\nSample LP Number values:")
    # print(test_df["LP Number"].dropna().head(30).to_string(index=False))
    # print("\nLP Number containing '/':")
    # print(test_df[test_df["LP Number"].astype(str).str.contains("/", regex=False, na=False)]["LP Number"].head(30).to_string(index=False))
    # print("\nNumber containing '/':", test_df["LP Number"].astype(str).str.contains("/", regex=False, na=False).sum())
    # print("\nLP Number statistics:")
    # print("Non-null:", test_df["LP Number"].notna().sum())
    # print("Null:", test_df["LP Number"].isna().sum())
    # # --------------------------------------------------------------------

    unmatched = test_df[test_df["Event Id"].isna()]

    if len(unmatched) > 0:
        print("WARNING:")
        print(f"{len(unmatched)} images from extracted.csv have no matching Image Id in the project CSV.")
        print("These images will be skipped during testing.")

    test_df = test_df[test_df["Event Id"].notna()].copy()
    test_df["true_label_int"] = (test_df["LP Number"].apply(lambda x: get_true_label(x, stacked_symbol)))
    test_df["true_label_str"] = (test_df["true_label_int"].map({0: "not_stacked", 1: "stacked"}))

    print(f"Matched test images: {len(test_df)}")
    print(f"Stacked GT: {int(test_df['true_label_int'].sum())}")
    print(f"Not stacked GT: {int((test_df['true_label_int'] == 0).sum())}")

    return test_df


# ================================================================
# Main
# ================================================================

def main(cfg_name: PathLike):
    CFG_ROOT = Path.cwd() / "configs"
    CFG_NAME = cfg_name

    print("-----------------------------------------------------------------")
    print(f"Config: {CFG_NAME}")
    print(f"Config root: {CFG_ROOT}")
    print("-----------------------------------------------------------------")

    with open(CFG_ROOT / CFG_NAME,"r",encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    EXTRACTED_CSV_PATH = Path(cfg["EXTRACTED_CSV_PATH"])
    PROJECT_CSV_PATH = Path(cfg["PROJECT_CSV_PATH"])
    MODEL_PATH = Path(cfg["MODEL_PATH"])
    OUTPUT_DIR = Path(cfg["EVAL_OUTPUT_DIR"])
    save_images_flag = cfg.get("SAVE_IMAGES", True)
    print("SAVE_IMAGES: ", save_images_flag)

    MODEL_TYPE = cfg.get("MODEL_TYPE","mobilenet_v2")
    THRESHOLD = float(cfg["THRESHOLD"])
    batch_size = int(cfg.get("BATCH_SIZE", 64))
    if batch_size < 1:
        raise ValueError(f"BATCH_SIZE must be at least 1, got {batch_size}")
    
    img_width = int(cfg["IMAGE_WIDTH"])
    img_height = int(cfg["IMAGE_HEIGHT"])
    target_size = (img_width, img_height)
    stacked_symbol = cfg.get("STACKED_SYMBOL", "/")

    project_id = PROJECT_CSV_PATH.stem
    CSV_REPORT = (OUTPUT_DIR / "predictions.csv")
    ERRORS_REPORT = (OUTPUT_DIR / "errors.csv")
    EVAL_REPORT = (OUTPUT_DIR / "evaluation.csv")
    RT_REPORT = (OUTPUT_DIR / f"rt_{project_id}.txt")

    transform = T.Compose(
        [
            T.ConvertImageDtype(torch.float32),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    ).to(DEVICE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CORRECT_DIR = (OUTPUT_DIR / "correct")
    INCORRECT_DIR = (OUTPUT_DIR / "incorrect")
    CORRECT_DIR.mkdir(parents=True,exist_ok=True)
    INCORRECT_DIR.mkdir(parents=True,exist_ok=True)

    test_df = load_test_data(EXTRACTED_CSV_PATH, PROJECT_CSV_PATH, stacked_symbol)

    total_images = len(test_df)

    if total_images == 0:
        raise RuntimeError(
            "No test images found after joining "
            "extracted.csv with project CSV."
        )

    print("Loading model...")
    model = load_model(MODEL_PATH, model_type=MODEL_TYPE)
    print(f"Model [{MODEL_TYPE}] loaded.")
    print(f"Device: {DEVICE}")
    print(f"Project ID: {project_id}")
    print(f"Total test images: {total_images}")
    print(f"Threshold: {THRESHOLD}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {img_width}x{img_height}")

    correct_count = 0

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    error_count = 0

    with open(
        CSV_REPORT,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as f_pred, open(
        ERRORS_REPORT,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as f_errors, open(
        RT_REPORT,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as f_rt:

        writer_pred = csv.writer(f_pred)
        writer_errors = csv.writer(f_errors)
        writer_rt = csv.writer(f_rt)

        # --------------------------------------------------------
        # predictions.csv
        # --------------------------------------------------------

        writer_pred.writerow(
            [
                "image_id",
                "event_id",
                "path",
                "lp_number",
                "lp_state",
                "true_label",
                "predicted_label",
                "probability_stacked",
                "predicted_confidence",
                "is_correct",
            ]
        )

        # --------------------------------------------------------
        # errors.csv
        # Only misclassified images (FP / FN).
        # --------------------------------------------------------

        writer_errors.writerow(
            [
                "image_id",
                "event_id",
                "path",
                "lp_number",
                "lp_state",
                "true_label",
                "predicted_label",
                "probability_stacked",
                "predicted_confidence",
                "error_type",
            ]
        )

        # --------------------------------------------------------
        # rt_<project>.txt
        #
        # This is technically CSV content despite .txt extension.
        # --------------------------------------------------------

        writer_rt.writerow(
            [
                "Event Id",
                "Lpr",
                "Lpr Confidence",
                "State",
                "State Confidence",
                "PlateType",
                "PlateType Confidence",
            ]
        )

        # --------------------------------------------------------
        # Inference
        # --------------------------------------------------------

        pending = []

        def score_image(row, image_path, img, probability_stacked):
            nonlocal correct_count, tp, tn, fp, fn

            pred_int = (1 if probability_stacked >= THRESHOLD else 0)
            pred_str = ("stacked" if pred_int == 1 else "not_stacked")

            if pred_int == 1:
                predicted_confidence = (probability_stacked)
            else:
                predicted_confidence = (1.0 - probability_stacked)

            true_int = int(row["true_label_int"])
            true_str = str(row["true_label_str"])
            is_correct = (pred_int == true_int)

            if is_correct:
                correct_count += 1
            if (pred_int == 1 and true_int == 1):
                tp += 1
            elif (pred_int == 1 and true_int == 0):
                fp += 1
            elif (pred_int == 0 and true_int == 0):
                tn += 1
            elif (pred_int == 0 and true_int == 1):
                fn += 1

            if save_images_flag:
                result_img = draw_result_on_image(
                    img,
                    pred_str,
                    true_str,
                    probability_stacked,
                )
                subfolder = (CORRECT_DIR if is_correct else INCORRECT_DIR)
                filename = os.path.basename(image_path)
                save_path = (subfolder / f"{predicted_confidence:.2f}_{filename}")
                result_img.save(save_path)

            writer_pred.writerow(
                [
                    row["Image Id"],
                    row["Event Id"],
                    image_path,
                    row["LP Number"],
                    row["LP State"],
                    true_str,
                    pred_str,
                    round(probability_stacked, 6),
                    round(predicted_confidence,6),
                    is_correct,
                ]
            )

            if not is_correct:
                if true_int == 1 and pred_int == 0:
                    error_type = "FN"
                elif true_int == 0 and pred_int == 1:
                    error_type = "FP"
                else:
                    error_type = "UNKNOWN"

                writer_errors.writerow(
                    [
                        row["Image Id"],
                        row["Event Id"],
                        image_path,
                        row["LP Number"],
                        row["LP State"],
                        true_str,
                        pred_str,
                        round(probability_stacked, 6),
                        round(predicted_confidence, 6),
                        error_type,
                    ]
                )

            writer_rt.writerow(
                [
                    row["Event Id"],
                    row["LP Number"],
                    100,
                    row["LP State"],
                    90.0,
                    pred_str,
                    round(predicted_confidence * 100, 2),
                ]
            )

        def flush_batch():
            nonlocal error_count
            if not pending:
                return
            try:
                batch = torch.stack([item["tensor"] for item in pending], dim=0)
                output = model(batch)
                probabilities = torch.sigmoid(output).detach().view(-1).cpu().tolist()
                if len(probabilities) != len(pending):
                    raise RuntimeError(
                        f"model returned {len(probabilities)} scores for {len(pending)} images"
                    )
            except Exception as e:
                error_count += len(pending)
                print(f"\nERROR while running a batch of {len(pending)}: {e}")
                pending.clear()
                return
            for item, probability_stacked in zip(pending, probabilities):
                score_image(
                    item["row"],
                    item["image_path"],
                    item["img"],
                    probability_stacked,
                )
            pending.clear()

        with torch.no_grad():

            for _, row in tqdm(
                test_df.iterrows(),
                total=total_images,
                desc="Testing",
            ):
                image_path = str(row["Plate Path"])
                try:
                    img = Image.open(image_path).convert("RGB")
                    resized_img = pad_and_resize(img, target_size=target_size)
                    tensor_img = F.pil_to_tensor(resized_img)
                    tensor = transform(tensor_img).to(DEVICE)
                    pending.append(
                        {
                            "row": row,
                            "image_path": image_path,
                            "img": img if save_images_flag else None,
                            "tensor": tensor,
                        }
                    )
                except Exception as e:
                    error_count += 1
                    print(f"\nERROR while processing {image_path}: {e}")
                if len(pending) >= batch_size:
                    flush_batch()
            flush_batch()

    # ================================================================
    # Evaluation
    # ================================================================

    processed_images = (
        total_images - error_count
    )

    accuracy = (
        correct_count / processed_images
        if processed_images > 0
        else 0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    # ------------------------------------------------------------
    # Evaluation CSV
    # ------------------------------------------------------------

    eval_summary = [
        {
            "model_type": MODEL_TYPE,
            "model_path": str(MODEL_PATH),
            "project_id": project_id,
            "extracted_csv": str(
                EXTRACTED_CSV_PATH
            ),
            "project_csv": str(
                PROJECT_CSV_PATH
            ),
            "total_images": total_images,
            "processed_images": processed_images,
            "errors": error_count,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "correct_predictions": correct_count,
            "accuracy": round(
                accuracy,
                4,
            ),
            "precision": round(
                precision,
                4,
            ),
            "recall": round(
                recall,
                4,
            ),
            "f1_score": round(
                f1,
                4,
            ),
            "conf_threshold": THRESHOLD,
        }
    ]

    eval_df = pd.DataFrame(eval_summary)
    eval_df.to_csv(EVAL_REPORT, index=False, encoding="utf-8")

    # ================================================================
    # Console summary
    # ================================================================
    print("=" * 60)
    print(f"Evaluation [{MODEL_TYPE}]")
    print(f"Project: {project_id}")
    print(f"Confidence threshold: {THRESHOLD}")
    print("=" * 60)
    print(f"Total images:       {total_images}")
    print(f"Processed images:   {processed_images}")
    print(f"Errors:             {error_count}")
    print(f"Correct predictions: {correct_count}")
    print(f"Accuracy:           {accuracy * 100:.2f}%")
    print("-" * 60)
    print(f"TP (Stacked):       {tp}")
    print(f"TN (Not Stacked):   {tn}")
    print(f"FP:                 {fp}")
    print(f"FN:                 {fn}")
    print("-" * 60)
    print(f"Precision:          {precision * 100:.2f}%")
    print(f"Recall:             {recall * 100:.2f}%")
    print(f"F1:                 {f1 * 100:.2f}%")
    print("=" * 60)
    print("Output files:")
    print(f"Predictions CSV:    {CSV_REPORT}")
    print(f"Errors CSV:         {ERRORS_REPORT}")
    print(f"Evaluation CSV:     {EVAL_REPORT}")
    print(f"RT report:          {RT_REPORT}")
    print(f"Correct images:     {CORRECT_DIR}")
    print(f"Incorrect images:   {INCORRECT_DIR}")


if __name__ == "__main__":
    fire.Fire(main)