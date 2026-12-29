"""Pack the trained models the application needs into one file, to attach to a GitHub Release.

Usage: python scripts/pack_models.py models-v2

Give each release a new name. Writes dist/procureiq-models.zip, and demo/models.sha256, which tells the application what to
download. Publish the release before pushing demo/models.sha256: the application then replaces its models by itself.
"""
import hashlib
import re
import sys
import zipfile
from pathlib import Path

if len(sys.argv) != 2 or not re.fullmatch(r"[\w.-]+", sys.argv[1]):
    sys.exit("Give the name of the new release, such as models-v2")
MODELS = Path("models")
OUT = Path("dist/procureiq-models.zip")
MEANING = MODELS / "pretrained" / "models--sentence-transformers--all-MiniLM-L6-v2"

files = [p for folder in (MODELS / "fields", MEANING / "refs", MEANING / "snapshots") for p in folder.rglob("*") if p.is_file()]
files += [MODELS / "ocr" / "PP-OCRv6_rec_medium.pth", MODELS / "ocr" / "ppocrv6_dict.txt"]
OUT.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
    for file in files:
        archive.write(file, file.relative_to(MODELS).as_posix())
with open(OUT, "rb") as packed:
    digest = hashlib.file_digest(packed, "sha256").hexdigest()
Path("demo/models.sha256").write_text(f"{digest}  {sys.argv[1]}/{OUT.name}\n", encoding="ascii")
print(f"{OUT}: {OUT.stat().st_size / 1e6:.0f} MB, {digest}")
