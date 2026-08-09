"""Validate a local UniBind reproduction environment and required assets."""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
from pathlib import Path


CORE_PACKAGES = {
    "numpy": "numpy",
    "Pillow": "PIL",
    "einops": "einops",
    "timm": "timm",
    "iopath": "iopath",
    "fvcore": "fvcore",
    "ftfy": "ftfy",
}

MODALITY_ASSETS = {
    "image": (
        "ckpts/pretrained_weights.pt",
        "centre_embs/image_in_center_embeddings.pkl",
        "assets/image_chair.jpg",
        "assets/image_dog.jpg",
        "demo_for_image.py",
        "model.py",
    ),
}


def print_check(label: str, passed: bool, detail: str) -> None:
    marker = "PASS" if passed else "FAIL"
    print(f"[{marker}] {label}: {detail}")


def check_imports() -> bool:
    passed = True
    for display_name, module_name in CORE_PACKAGES.items():
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            print_check(display_name, True, str(version))
        except Exception as exc:  # noqa: BLE001 - diagnostics should report all failures
            passed = False
            print_check(display_name, False, str(exc))
    return passed


def check_torch() -> bool:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print_check("PyTorch", False, str(exc))
        return False

    print_check("PyTorch", True, torch.__version__)
    cuda_ready = torch.cuda.is_available()
    if cuda_ready:
        gpu = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda or "unknown"
        print_check("CUDA", True, f"runtime {cuda_version}; device {gpu}")
    else:
        print_check("CUDA", False, "torch.cuda.is_available() returned False")
    return cuda_ready


def check_project(root: Path, modality: str) -> bool:
    if not root.is_dir():
        print_check("Upstream project", False, f"directory not found: {root}")
        return False

    print_check("Upstream project", True, str(root.resolve()))
    passed = True
    for relative_path in MODALITY_ASSETS[modality]:
        candidate = root / relative_path
        exists = candidate.is_file()
        passed = passed and exists
        print_check(relative_path, exists, "found" if exists else "missing")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check Python, CUDA, dependencies, and UniBind assets."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("external/UniBind"),
        help="Path to the cloned QC-LY/UniBind repository.",
    )
    parser.add_argument(
        "--modality",
        choices=sorted(MODALITY_ASSETS),
        default="image",
        help="Modality whose minimum demo assets should be validated.",
    )
    args = parser.parse_args()

    print("UniBind environment verification")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print()

    imports_ok = check_imports()
    torch_ok = check_torch()
    project_ok = check_project(args.project_root, args.modality)

    print()
    if imports_ok and torch_ok and project_ok:
        print("Environment is ready for the selected upstream demo.")
        return 0

    print("Environment is incomplete. Resolve the FAIL items above and rerun this check.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

