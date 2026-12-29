"""Download a pinned version of the dataset and verify its checksum."""
import hashlib
import shutil
from pathlib import Path

import kagglehub

DATASET = "uciml/sms-spam-collection-dataset/versions/1"
TARGET = Path("data/raw/spam.csv")
CHECKSUM = Path("metadata/spam.csv.sha256")

if not TARGET.exists():
    source = Path(kagglehub.dataset_download(DATASET)) / "spam.csv"
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, TARGET)

TARGET.chmod(0o444)  # raw data is read-only

digest = hashlib.sha256(TARGET.read_bytes()).hexdigest()
if CHECKSUM.exists():
    if digest != CHECKSUM.read_text().split()[0]:
        raise SystemExit(f"Checksum mismatch for {TARGET}")
    print("Checksum OK")
else:
    CHECKSUM.write_text(f"{digest}  {TARGET}\n")
    print(f"Checksum recorded in {CHECKSUM}: commit this file")
