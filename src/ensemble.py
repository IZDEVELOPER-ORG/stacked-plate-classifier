import csv
import math
from pathlib import Path
from os import PathLike
from typing import Dict

import fire
import pandas as pd
import yaml

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


# ============================================================
# Configuration
# ============================================================

MODELS = [
    "mobilenet_v2",
    "mobilenet_v3_large",
    "efficientnet_b0",
    "efficientnet_b2",
    "efficientnet_v2_s",
    "resnet50",
    "convnext_tiny",
    "swin_t",
]

REQUIRED_COLUMNS = [
    "image_id",
    "event_id",
    "path",
    "lp_number",
    "lp_state",
    "true_label",
    "predicted_label",
    "probability_stacked",
]

METADATA_COLUMNS = [
    "event_id",
    "path",
    "lp_number",
    "lp_state",
    "true_label",
]

VALID_LABELS = {"stacked", "not_stacked"}


# ============================================================
# Helpers
# ============================================================

def load_config(cfg_name: PathLike) -> dict:
    """
    Load YAML configuration.
    Relative config paths are resolved from configs/.
    """
    cfg_path = Path(cfg_name)

    if not cfg_path.is_absolute():
        cfg_path = Path.cwd() / "configs" / cfg_path

    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {cfg_path}"
        )

    with cfg_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML dictionary.")

    return config


def validate_config(config: dict) -> None:
    """
    Validate configuration parameters.
    """
    required_keys = [
        "PROJECT_CSV_PATH",
        "RESULTS_ROOT",
        "EVAL_OUTPUT_DIR",
        "MODELS",
        "THRESHOLD",
    ]

    missing_keys = [
        key for key in required_keys
        if key not in config
    ]

    if missing_keys:
        raise ValueError(
            f"Missing configuration keys: {missing_keys}"
        )

    project_csv_path = Path(config["PROJECT_CSV_PATH"])

    if not project_csv_path.exists():
        raise FileNotFoundError(
            f"Project CSV not found: {project_csv_path}"
        )

    models = config["MODELS"]

    if not isinstance(models, list) or not models:
        raise ValueError("MODELS must be a non-empty list.")

    if len(models) != len(set(models)):
        raise ValueError("MODELS contains duplicate entries.")

    unknown_models = [
        model for model in models
        if model not in MODELS
    ]

    if unknown_models:
        raise ValueError(
            f"Unknown models: {unknown_models}"
        )

    threshold = float(config["THRESHOLD"])

    if not 0 <= threshold <= 1:
        raise ValueError("THRESHOLD must be between 0 and 1.")

    weights = config.get("WEIGHTS")

    if weights is not None:
        if not isinstance(weights, dict):
            raise ValueError("WEIGHTS must be a dictionary or null.")

        if set(weights) != set(models):
            raise ValueError(
                "WEIGHTS must contain exactly the models "
                "listed in MODELS."
            )

        for model, weight in weights.items():
            weight = float(weight)

            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(
                    f"Weight for {model} must be a positive finite number."
                )


def get_model_weights(config: dict) -> dict:
    """
    Return model weights.
    If WEIGHTS is null, all models have equal weights.
    """
    models = config["MODELS"]
    weights = config.get("WEIGHTS")

    if weights is None:
        return {
            model: 1.0
            for model in models
        }

    return {
        model: float(weights[model])
        for model in models
    }


def safe_float(value) -> float:
    """
    Convert a value to float.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


# ============================================================
# CSV Loading
# ============================================================

def load_model_predictions(
    results_root: Path,
    model: str,
    project_id: str,
) -> pd.DataFrame:
    """
    Load predictions.csv for one model.
    """
    csv_path = (
        results_root
        / model
        / project_id
        / "predictions.csv"
    )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Predictions file not found for {model}: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{model}: missing columns in {csv_path}: "
            f"{missing_columns}"
        )

    if df.empty:
        raise ValueError(
            f"{model}: predictions.csv is empty."
        )

    if df["image_id"].isna().any():
        raise ValueError(
            f"{model}: image_id contains empty values."
        )

    if df["image_id"].duplicated().any():
        duplicates = df.loc[
            df["image_id"].duplicated(),
            "image_id",
        ].tolist()

        raise ValueError(
            f"{model}: duplicate image_id values: {duplicates[:10]}"
        )

    df["predicted_label"] = (
        df["predicted_label"].astype(str).str.strip()
    )

    invalid_labels = (
        set(df["predicted_label"].unique()) - VALID_LABELS
    )

    if invalid_labels:
        raise ValueError(
            f"{model}: invalid predicted labels: {invalid_labels}"
        )

    df["true_label"] = (
        df["true_label"].astype(str).str.strip()
    )

    invalid_true_labels = (
        set(df["true_label"].unique()) - VALID_LABELS
    )

    if invalid_true_labels:
        raise ValueError(
            f"{model}: invalid true labels: {invalid_true_labels}"
        )

    df["probability_stacked"] = pd.to_numeric(
        df["probability_stacked"],
        errors="coerce",
    )

    if df["probability_stacked"].isna().any():
        raise ValueError(
            f"{model}: probability_stacked contains invalid values."
        )

    probabilities = df["probability_stacked"]

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            f"{model}: probability_stacked must be between 0 and 1."
        )

    return df


def values_equal(first, second) -> bool:
    """
    Compare metadata values, treating two missing values as equal.
    """
    if pd.isna(first) and pd.isna(second):
        return True

    return str(first) == str(second)


def merge_model_predictions(
    model_dfs: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Merge predictions using the intersection of image_id values.

    Metadata is checked between all models to ensure that
    predictions refer to the same images and ground truth.
    """
    models = list(model_dfs.keys())

    if not models:
        raise ValueError("No model predictions provided.")

    common_ids = set(model_dfs[models[0]]["image_id"])

    for model in models[1:]:
        common_ids &= set(model_dfs[model]["image_id"])

    if not common_ids:
        raise ValueError(
            "No common image_id values found between models."
        )

    print("\nImage intersection:")
    for model in models:
        model_ids = set(model_dfs[model]["image_id"])
        excluded = len(model_ids - common_ids)

        print(
            f"  {model}: "
            f"{len(model_ids)} images, "
            f"{excluded} excluded"
        )

    common_ids = sorted(common_ids, key=str)

    first_model = models[0]

    base_df = (
        model_dfs[first_model]
        .set_index("image_id")
        .loc[common_ids, METADATA_COLUMNS]
        .copy()
    )

    for model in models:
        model_df = (
            model_dfs[model]
            .set_index("image_id")
            .loc[common_ids]
        )

        # Check metadata consistency.
        for column in METADATA_COLUMNS:
            first_values = base_df[column]
            current_values = model_df[column]

            mismatches = [
                image_id
                for image_id in common_ids
                if not values_equal(
                    first_values.loc[image_id],
                    current_values.loc[image_id],
                )
            ]

            if mismatches:
                raise ValueError(
                    f"Metadata mismatch for model '{model}', "
                    f"column '{column}'. "
                    f"Examples: {mismatches[:10]}"
                )

        base_df[f"prediction_{model}"] = (
            model_df["predicted_label"]
        )

        base_df[f"probability_{model}"] = (
            model_df["probability_stacked"]
        )

    base_df = base_df.reset_index()

    print(
        f"\nCommon images used for evaluation: {len(base_df)}"
    )

    return base_df

# ============================================================
# Ensemble Methods
# ============================================================

def calculate_soft_voting(
    df: pd.DataFrame,
    models: list,
    threshold: float,
    weights: dict,
) -> pd.DataFrame:
    """
    Soft voting:
    Weighted average of stacked probabilities.
    """
    result = df.copy()

    total_weight = sum(weights.values())

    weighted_probability = sum(result[f"probability_{model}"] * weights[model] for model in models) / total_weight

    result["probability_stacked"] = weighted_probability
    result["predicted_label"] = (weighted_probability >= threshold).map({True: "stacked", False: "not_stacked"})
    result["predicted_confidence"] = (result["probability_stacked"].where(result["predicted_label"] == "stacked",1 - result["probability_stacked"]))
    result["is_correct"] = (result["predicted_label"] == result["true_label"])

    return result


def calculate_majority_voting(
    df: pd.DataFrame,
    models: list,
) -> pd.DataFrame:
    """
    Majority voting:
    The class predicted by the majority of models wins.

    Tie is resolved in favor of not_stacked.
    """
    result = df.copy()

    prediction_columns = [f"prediction_{model}" for model in models]

    stacked_votes = (result[prediction_columns] == "stacked").sum(axis=1)

    not_stacked_votes = (len(models) - stacked_votes)

    result["stacked_votes"] = stacked_votes
    result["not_stacked_votes"] = not_stacked_votes
    result["predicted_label"] = (stacked_votes > not_stacked_votes).map({True: "stacked", False: "not_stacked"})
    result["predicted_confidence"] = (result[["stacked_votes", "not_stacked_votes"]].max(axis=1) / len(models))
    result["is_correct"] = (result["predicted_label"] == result["true_label"])

    return result


def calculate_or_voting(
    df: pd.DataFrame,
    models: list,
) -> pd.DataFrame:
    """
    OR voting:
    If at least one model predicts stacked,
    the ensemble predicts stacked.
    """
    result = df.copy()

    prediction_columns = [f"prediction_{model}" for model in models]

    stacked_votes = (result[prediction_columns] == "stacked").sum(axis=1)

    not_stacked_votes = (len(models) - stacked_votes)

    result["stacked_votes"] = stacked_votes
    result["not_stacked_votes"] = not_stacked_votes
    result["predicted_label"] = (stacked_votes > 0).map({True: "stacked", False: "not_stacked"})
    result["predicted_confidence"] = (result["stacked_votes"].where(result["predicted_label"] == "stacked", result["not_stacked_votes"]) / len(models))
    result["is_correct"] = (result["predicted_label"] == result["true_label"])

    return result


# ============================================================
# Evaluation
# ============================================================

def calculate_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    method: str,
    method_type: str,
) -> dict:
    """
    Calculate classification metrics for stacked class.
    """
    y_true = y_true.astype(str)
    y_pred = y_pred.astype(str)

    tp = (
        (y_true == "stacked")
        & (y_pred == "stacked")
    ).sum()

    tn = (
        (y_true == "not_stacked")
        & (y_pred == "not_stacked")
    ).sum()

    fp = (
        (y_true == "not_stacked")
        & (y_pred == "stacked")
    ).sum()

    fn = (
        (y_true == "stacked")
        & (y_pred == "not_stacked")
    ).sum()

    total = tp + tn + fp + fn

    accuracy = (
        (tp + tn) / total
        if total else 0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) else 0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) else 0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    return {
        "method": method,
        "type": method_type,
        "total_images": int(total),
        "accuracy": round(accuracy * 100, 2),
        "precision_stacked": round(precision * 100, 2),
        "recall_stacked": round(recall * 100, 2),
        "f1_stacked": round(f1 * 100, 2),
        "specificity": round(specificity * 100, 2),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


def evaluate_models(
    df: pd.DataFrame,
    ensemble_results: Dict[str, pd.DataFrame],
    models: list,
) -> pd.DataFrame:
    """
    Evaluate individual models and all ensemble methods
    using the same image set.
    """
    results = []

    # Individual models.
    for model in models:
        prediction_column = f"prediction_{model}"

        metrics = calculate_metrics(
            y_true=df["true_label"],
            y_pred=df[prediction_column],
            method=model,
            method_type="individual",
        )

        results.append(metrics)

    # Ensemble methods.
    for method, predictions in ensemble_results.items():
        metrics = calculate_metrics(
            y_true=predictions["true_label"],
            y_pred=predictions["predicted_label"],
            method=method,
            method_type="ensemble",
        )

        results.append(metrics)

    return pd.DataFrame(results)


def print_evaluation(evaluation_df: pd.DataFrame) -> None:
    """
    Print evaluation comparison table.
    """
    columns = [
        "method",
        "type",
        "accuracy",
        "precision_stacked",
        "recall_stacked",
        "f1_stacked",
        "specificity",
        "false_positives",
        "false_negatives",
    ]

    print("\n" + "=" * 100)
    print("MODEL AND ENSEMBLE COMPARISON")
    print("=" * 100)

    print(
        evaluation_df[columns].to_string(index=False)
    )

    print("=" * 100)


# ============================================================
# Reports
# ============================================================

def save_predictions(
    df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Save predictions.csv.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "predictions.csv"

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )

    print(f"Saved predictions: {output_path}")


def save_errors(
    df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Save incorrectly classified images.
    """
    errors = df.loc[
        ~df["is_correct"].astype(bool)
    ].copy()

    errors["error_type"] = errors.apply(
        lambda row: (
            "FP"
            if row["predicted_label"] == "stacked"
            else "FN"
        ),
        axis=1,
    )

    output_path = output_dir / "errors.csv"

    errors.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )

    print(
        f"Saved errors: {output_path} "
        f"({len(errors)} images)"
    )


def save_reviewtool(
    df: pd.DataFrame,
    output_dir: Path,
    project_id: str,
    lp_confidence: int = 100,
    state_confidence: float = 90.0,
) -> None:
    """
    Save ReviewTool TXT file.

    Required column order:
    Event Id
    Lpr
    Lpr Confidence
    State
    State Confidence
    PlateType
    PlateType Confidence
    """
    output_path = output_dir / f"rt_{project_id}.txt"

    columns = [
        "Event Id",
        "Lpr",
        "Lpr Confidence",
        "State",
        "State Confidence",
        "PlateType",
        "PlateType Confidence",
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(columns)

        for _, row in df.iterrows():
            confidence = safe_float(
                row["predicted_confidence"]
            ) * 100

            writer.writerow([
                row["event_id"],
                row["lp_number"],
                lp_confidence,
                row["lp_state"],
                state_confidence,
                row["predicted_label"],
                round(confidence, 2),
            ])

    print(f"Saved ReviewTool file: {output_path}")


# ============================================================
# Visualization
# ============================================================

def load_font(size: int = 24):
    """
    Load a font with a fallback to the default PIL font.
    """
    font_candidates = [
        "arial.ttf",
        "DejaVuSans.ttf",
    ]

    for font_name in font_candidates:
        try:
            return ImageFont.truetype(
                font_name,
                size,
            )
        except OSError:
            continue

    return ImageFont.load_default()


def draw_result_on_image(
    image: Image.Image,
    predicted_label: str,
    true_label: str,
    confidence: float,
) -> Image.Image:
    """
    Add a result panel below the original image.
    """
    image = image.convert("RGB")

    width, height = image.size
    panel_height = 65

    result = Image.new(
        "RGB",
        (width, height + panel_height),
        "white",
    )

    result.paste(image, (0, 0))

    draw = ImageDraw.Draw(result)

    is_correct = predicted_label == true_label

    bar_color = (
        (40, 180, 80)
        if is_correct
        else (220, 50, 50)
    )

    draw.rectangle(
        [
            (0, height),
            (width, height + 7),
        ],
        fill=bar_color,
    )

    font = load_font(22)

    text = (
        f"Pred: {predicted_label} | "
        f"True: {true_label} | "
        f"Confidence: {confidence * 100:.2f}%"
    )

    draw.text(
        (12, height + 20),
        text,
        fill="black",
        font=font,
    )

    return result


def save_visual_results(
    df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Save annotated images into correct/incorrect folders.
    """
    correct_dir = output_dir / "correct"
    incorrect_dir = output_dir / "incorrect"

    correct_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    incorrect_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    missing_images = 0

    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc="Saving images",
    ):
        image_path = Path(str(row["path"]))

        if not image_path.exists():
            missing_images += 1
            continue

        predicted_label = row["predicted_label"]
        true_label = row["true_label"]

        confidence = safe_float(
            row["predicted_confidence"]
        )

        try:
            with Image.open(image_path) as image:
                annotated_image = draw_result_on_image(
                    image=image,
                    predicted_label=predicted_label,
                    true_label=true_label,
                    confidence=confidence,
                )

                destination_dir = (
                    correct_dir
                    if predicted_label == true_label
                    else incorrect_dir
                )

                image_id = str(row["image_id"])
                filename = (
                    f"{confidence:.4f}_"
                    f"{image_id}_"
                    f"{image_path.name}"
                )

                annotated_image.save(
                    destination_dir / filename,
                    quality=95,
                )

        except Exception as error:
            print(
                f"\nFailed to process image "
                f"{image_path}: {error}"
            )

    correct_count = int(
        (df["is_correct"] == True).sum()
    )

    incorrect_count = len(df) - correct_count

    print("\nVisual results:")
    print(f"  Correct: {correct_count}")
    print(f"  Incorrect: {incorrect_count}")
    print(f"  Missing images: {missing_images}")


# ============================================================
# Main
# ============================================================

def main(cfg_name: PathLike = "ensemble.yaml") -> None:
    """
    Run ensemble evaluation.
    """
    print("=" * 80)
    print("STACKED PLATE ENSEMBLE EVALUATION")
    print("=" * 80)

    # --------------------------------------------------------
    # Load configuration
    # --------------------------------------------------------

    config = load_config(cfg_name)

    validate_config(config)

    project_csv_path = Path(
        config["PROJECT_CSV_PATH"]
    )

    results_root = Path(
        config["RESULTS_ROOT"]
    )

    output_root = Path(
        config["EVAL_OUTPUT_DIR"]
    )

    project_id = project_csv_path.stem

    models = config["MODELS"]
    threshold = float(config["THRESHOLD"])
    weights = get_model_weights(config)

    save_predictions_flag = config.get(
        "SAVE_PREDICTIONS", True
    )

    save_errors_flag = config.get(
        "SAVE_ERRORS", True
    )

    save_evaluation_flag = config.get(
        "SAVE_EVALUATION", True
    )

    save_reviewtool_flag = config.get(
        "SAVE_REVIEWTOOL", True
    )

    save_images_flag = config.get(
        "SAVE_IMAGES", True
    )

    lp_confidence = config.get(
        "LP_CONFIDENCE", 100
    )

    state_confidence = config.get(
        "STATE_CONFIDENCE", 90.0
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"\nProject ID: {project_id}")
    print(f"Models: {models}")
    print(f"Threshold: {threshold}")
    print(f"Weights: {weights}")
    print(f"Output directory: {output_root}")

    # --------------------------------------------------------
    # Load model predictions
    # --------------------------------------------------------

    print("\nLoading model predictions...")

    model_dfs = {}

    for model in models:
        print(f"\nLoading {model}...")

        model_dfs[model] = load_model_predictions(
            results_root=results_root,
            model=model,
            project_id=project_id,
        )

        print(
            f"  Loaded {len(model_dfs[model])} predictions."
        )

    # --------------------------------------------------------
    # Merge predictions
    # --------------------------------------------------------

    print("\nMerging predictions...")

    merged_df = merge_model_predictions(
        model_dfs=model_dfs,
    )

    # --------------------------------------------------------
    # Calculate all ensemble methods
    # --------------------------------------------------------

    print("\nCalculating ensemble predictions...")

    ensemble_results = {
        "soft_voting": calculate_soft_voting(
            df=merged_df,
            models=models,
            threshold=threshold,
            weights=weights,
        ),

        "majority_voting": calculate_majority_voting(
            df=merged_df,
            models=models,
        ),

        "or_voting": calculate_or_voting(
            df=merged_df,
            models=models,
        ),
    }

    # --------------------------------------------------------
    # Evaluate individual models and ensembles
    # --------------------------------------------------------

    print("\nEvaluating models and ensembles...")

    evaluation_df = evaluate_models(
        df=merged_df,
        ensemble_results=ensemble_results,
        models=models,
    )

    print_evaluation(evaluation_df)

    if save_evaluation_flag:
        evaluation_path = (
            output_root / "evaluation.csv"
        )

        evaluation_df.to_csv(
            evaluation_path,
            index=False,
            encoding="utf-8",
        )

        print(
            f"\nSaved evaluation: {evaluation_path}"
        )

    # --------------------------------------------------------
    # Save individual ensemble results
    # --------------------------------------------------------

    print("\nSaving ensemble results...")

    for method, predictions in ensemble_results.items():
        print("\n" + "=" * 80)
        print(f"Saving {method}")
        print("=" * 80)

        method_output_dir = output_root / method

        method_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if save_predictions_flag:
            save_predictions(
                df=predictions,
                output_dir=method_output_dir,
            )

        if save_errors_flag:
            save_errors(
                df=predictions,
                output_dir=method_output_dir,
            )

        if save_reviewtool_flag:
            save_reviewtool(
                df=predictions,
                output_dir=method_output_dir,
                project_id=project_id,
                lp_confidence=lp_confidence,
                state_confidence=state_confidence,
            )

        if save_images_flag:
            save_visual_results(
                df=predictions,
                output_dir=method_output_dir,
            )

    # --------------------------------------------------------
    # Finish
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("ENSEMBLE EVALUATION COMPLETED")
    print("=" * 80)

    print(f"\nOutput directory: {output_root}")

    print("\nEnsemble methods:")
    for method in ensemble_results:
        print(f"  - {method}")

    print("\nEvaluation:")
    print(f"  {output_root / 'evaluation.csv'}")


if __name__ == "__main__":
    fire.Fire(main)
