import fire
import yaml
import shutil
import pandas as pd
from tqdm import tqdm
from os import PathLike
from pathlib import Path
from sklearn.model_selection import train_test_split


def find_actual_image_path(RT_DRIVE_DIR: Path, raw_path: str) -> Path:
    """
        Normalize the path from the CSV to the correct OS format (replacing '\' with '/')
        and resolve possible path mismatches with the project folder.
    """
    clean_relative_path = raw_path.replace('\\', '/')
    
    path_candidate = RT_DRIVE_DIR / clean_relative_path
    if path_candidate.exists():
        return path_candidate

    return path_candidate


def process_dataset(
                    PROJECTS, 
                    PROJECTS_CSV_ROOT,
                    RT_DRIVE_DIR,
                    OUTPUT_DIR,
                    TRAIN_SIZE, 
                    TEST_SIZE,
                    VAL_SIZE
                    ):
    valid_rows = []
    missing_files = 0
    total_records = 0

    print("================ Data Collection ================")
    
    for project_id in PROJECTS:
        project_dir = PROJECTS_CSV_ROOT
        csv_path = project_dir / f"{project_id}.csv"

        if not csv_path.exists():
            print(f"[!] File not found, skipping project {project_id}: {csv_path}")
            continue

        print(f"\nReading file: {csv_path}")
        df = pd.read_csv(csv_path)

        # Filtering by image type
        df_plates = df[df["Image Type"].isin(["PLATE", "REAR_PLATE", "FRONT_PLATE"]) &
                       (df["LP Number"] != "Non Qualified") &
                       (df["Is Qualified"] == True) &
                       (df["Is Reviewed"] == True)].copy()
        
        print(f"[{project_id}] Found matching entries in CSV: {len(df_plates)}")
        total_records += len(df_plates)

        # Check if LP Number contains '/'
        df_plates["LP Number"] = df_plates["LP Number"].fillna("").astype(str)
        df_plates["is_stacked"] = df_plates["LP Number"].str.contains("/")

        # Keep rows with existing image files on disk
        for _, row in tqdm(df_plates.iterrows(), total=len(df_plates), desc=f"Checking files... {project_id}"):
            raw_path = str(row["Path"])
            src_path = find_actual_image_path(RT_DRIVE_DIR, raw_path)

            if not src_path.exists():
                missing_files += 1
                continue

            img_id = str(row.get("Image Id", ""))
            
            # Add project ID to the filename to avoid name collisions across projects!
            base_filename = f"{img_id}_{src_path.name}" if img_id else src_path.name
            filename = f"{base_filename}"
            
            row_dict = row.to_dict()
            row_dict["_src_path"] = src_path
            row_dict["_filename"] = filename
            row_dict["label_name"] = "stacked" if row["is_stacked"] else "not_stacked"
            row_dict["project_id"] = project_id
            
            valid_rows.append(row_dict)

    df_valid = pd.DataFrame(valid_rows)
    
    print("\n================ DATA COLLECTION SUMMARY ================")
    print(f"Total valid files across all projects: {len(df_valid)}")
    if missing_files > 0:
        print(f"Total missing files skipped: {missing_files}")

    if len(df_valid) == 0:
        print("No data to split. Exiting.")
        return

    # Dynamic splitting
    splits = {}

    if TEST_SIZE == 1.0 or TEST_SIZE == 1:
        print("\nAll data allocated exclusively to TEST set.")
        splits = {"test": df_valid}
    elif TRAIN_SIZE == 1.0 or TRAIN_SIZE == 1:
        print("\nAll data allocated exclusively to TRAIN set.")
        splits = {"train": df_valid}
    elif VAL_SIZE == 1.0 or VAL_SIZE == 1:
        print("\nAll data allocated exclusively to VAL set.")
        splits = {"val": df_valid}
    else:
        print("\nSplitting dataset into train/val/test...")
        train_df, temp_df = train_test_split(
            df_valid,
            test_size=(VAL_SIZE + TEST_SIZE),
            stratify=df_valid["label_name"],
            random_state=42,
        )

        ratio = VAL_SIZE / (VAL_SIZE + TEST_SIZE)
        val_df, test_df = train_test_split(
            temp_df,
            train_size=ratio,
            stratify=temp_df["label_name"],
            random_state=42,
        )

        splits = {"train": train_df, "val": val_df, "test": test_df}

    # Copy files and save final CSVs
    print("\n================ EXPORT ================")
    for split_name, split_df in splits.items():
        split_dir = OUTPUT_DIR / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        final_rows = []
        for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Compose {split_name}"):
            src_path = row["_src_path"]
            filename = row["_filename"]
            
            dst_path = split_dir / filename
            shutil.copy2(src_path, dst_path)
            
            row_copy = row.copy()
            row_copy["saved_path"] = str(dst_path)
            
            # Drop temporary columns
            for col in ["_src_path", "_filename", "label_name"]:
                if col in row_copy:
                    del row_copy[col]
            
            final_rows.append(row_copy)

        # Save CSV
        df_final = pd.DataFrame(final_rows)
        csv_path = OUTPUT_DIR / f"{split_name}.csv"
        df_final.to_csv(csv_path, index=False)
        
        stacked_cnt = len(df_final[df_final["is_stacked"] == True])
        print(f"[{split_name.upper()}] Saved: {len(df_final)} (stacked: {stacked_cnt}, not_stacked: {len(df_final) - stacked_cnt})")

    print("\n" + "=" * 50)
    print("Complete!")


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
    PROJECTS_CSV_ROOT = Path(cfg["PROJECTS_CSV_ROOT"])
    RT_DRIVE_DIR = Path(cfg["RT_DRIVE_DIR"])
    OUTPUT_DIR = Path(cfg["OUTPUT_DIR"])
    TRAIN_SIZE = cfg["TRAIN_SIZE"]
    VAL_SIZE = cfg["VAL_SIZE"]
    TEST_SIZE = cfg["TEST_SIZE"]
    print(PROJECTS)
    print("OUTPUT DIR:", OUTPUT_DIR)
    print("-----------------------------------------------------------------")
    process_dataset(PROJECTS, PROJECTS_CSV_ROOT, RT_DRIVE_DIR, OUTPUT_DIR, TRAIN_SIZE, TEST_SIZE,VAL_SIZE)


if __name__ == "__main__":
    fire.Fire(main)
