"""Install InsightFace without compiling its unused 3D-mesh extension.

Recognition only needs the ONNX detector and ArcFace model. The mesh
extension is a C++ module, and Windows machines often have no compiler for it.
"""

import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

PACKAGE_URL = "https://files.pythonhosted.org/packages/source/i/insightface/insightface-0.7.3.tar.gz"

SETUP_PY = """from setuptools import find_packages, setup

setup(
    name="insightface",
    version="0.7.3",
    description="InsightFace Python Library",
    packages=find_packages(exclude=("docs", "tests", "scripts")),
    include_package_data=True,
    install_requires=[
        "numpy>=1.26,<2",
        "onnx",
        "onnxruntime",
        "Pillow",
        "scikit-image",
        "requests",
        "tqdm",
    ],
    entry_points={
        "console_scripts": [
            "insightface-cli=insightface.commands.insightface_cli:main",
        ]
    },
)
"""


def main() -> None:
    print("Downloading InsightFace 0.7.3")
    with tempfile.TemporaryDirectory() as temp_dir:
        archive_path = Path(temp_dir) / "insightface.tar.gz"
        urllib.request.urlretrieve(PACKAGE_URL, archive_path)
        with tarfile.open(archive_path) as archive:
            archive.extractall(temp_dir, filter="data")
        package_root = Path(temp_dir) / "insightface-0.7.3"
        (package_root / "setup.py").write_text(SETUP_PY, encoding="utf-8")
        app_init = package_root / "insightface" / "app" / "__init__.py"
        app_init.write_text("from .face_analysis import *\n", encoding="utf-8")
        subprocess.check_call([sys.executable, "-m", "pip", "install", str(package_root)])
    print("InsightFace installed.")


if __name__ == "__main__":
    main()
