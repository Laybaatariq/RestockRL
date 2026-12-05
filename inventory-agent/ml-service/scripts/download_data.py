"""Download Kaggle competition data into ml-service/data/raw/.

Authentication is handled by the Kaggle CLI (run `kaggle auth login` once).
No token is read or stored in this file.
"""
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

COMPETITIONS = {
    "demand-forecasting-kernels-only": RAW_DIR,
}


def download(competition: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", competition, "-p", str(dest)],
        check=True,
    )
    zip_path = dest / f"{competition}.zip"
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    zip_path.unlink()
    print(f"Done: {competition} -> {dest}")


def main() -> None:
    for name, dest in COMPETITIONS.items():
        download(name, dest)


if __name__ == "__main__":
    main()