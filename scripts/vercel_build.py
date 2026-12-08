"""Install InsightFace and keep only the detector and ArcFace weights.

Vercel builds from git, and the model files are not in the repository. The
function bundle needs det_10g.onnx and w600k_r50.onnx on disk before the app
starts, because the deployed filesystem cannot download them later.
"""

import io
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = {"det_10g.onnx", "w600k_r50.onnx"}
ZIP_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"


def install_insightface() -> None:
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "install_insightface.py")])


def download_models() -> None:
    destination = ROOT / "models" / "buffalo_l"
    destination.mkdir(parents=True, exist_ok=True)
    minimum = {"det_10g.onnx": 1_000_000, "w600k_r50.onnx": 10_000_000}
    if all((destination / name).is_file() and (destination / name).stat().st_size >= minimum[name] for name in KEEP):
        print("Recognition models already present.")
        return
    print("Downloading buffalo_l. Only the detector and ArcFace files are kept.")
    with urllib.request.urlopen(ZIP_URL, timeout=180) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for info in archive.infolist():
            name = Path(info.filename).name
            if name not in KEEP:
                continue
            target = destination / name
            target.write_bytes(archive.read(info))
            print(f"Wrote {name} ({target.stat().st_size} bytes)")
    missing = [name for name in KEEP if not (destination / name).is_file()]
    if missing:
        raise SystemExit(f"Model pack did not contain {missing}")


def main() -> None:
    install_insightface()
    download_models()


if __name__ == "__main__":
    main()
