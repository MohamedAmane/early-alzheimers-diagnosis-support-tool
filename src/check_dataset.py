"""Check that the MRI slices can be linked to the OASIS-1 clinical table.

Each slice file name starts with the subject ID (e.g. ``OAS1_0028_MR1_mpr-1_101.jpg``
-> ``OAS1_0028_MR1``). This script counts how many slices match a row of the CSV.
"""
import argparse
import os
import sys

import pandas as pd

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
ID_LENGTH = 13  # "OAS1_XXXX_MR1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images-dir", default="data/raw/images",
                        help="Folder containing the class sub-folders of MRI slices")
    parser.add_argument("--clinical-csv", default="data/raw/oasis_cross-sectional.csv",
                        help="OASIS-1 cross-sectional clinical CSV")
    args = parser.parse_args()

    try:
        clinical_ids = set(pd.read_csv(args.clinical_csv)["ID"])
    except Exception as exc:  # noqa: BLE001 - report any read error and stop
        sys.exit(f"Could not read the clinical CSV: {exc}")
    print(f"Clinical CSV loaded: {len(clinical_ids)} subjects")

    total, matched, examples = 0, 0, []
    for root, _dirs, files in os.walk(args.images_dir):
        for file in files:
            if not file.lower().endswith(IMAGE_EXTENSIONS):
                continue
            total += 1
            subject_id = file[:ID_LENGTH]
            if subject_id in clinical_ids:
                matched += 1
                if len(examples) < 3:
                    examples.append(f"{file} -> {subject_id}")

    print(f"Slices found:            {total}")
    print(f"Slices linked to CSV:    {matched}")
    print(f"Slices without a match:  {total - matched}")
    for example in examples:
        print("  e.g.", example)
    if matched == 0:
        sys.exit("No slice could be linked to the CSV: check both paths.")


if __name__ == "__main__":
    main()
