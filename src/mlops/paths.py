"""Path and import helpers that work identically in the standalone package and the team repository."""

import sys
from pathlib import Path
from typing import Iterable, Optional

ROOT_DIR = Path(__file__).resolve().parents[2]


def ensure_project_paths() -> None:
    """Ensure project root (and third_party_person1 fallback if present) are on sys.path."""
    root_str = str(ROOT_DIR)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    fallback = ROOT_DIR / "third_party_person1"
    if fallback.is_dir() and str(fallback) not in sys.path:
        sys.path.append(str(fallback))


def import_srresnet():
    """Return (SRResNet, create_model_from_config) regardless of repo vs standalone layout."""
    ensure_project_paths()
    try:
        from src.models.srresnet import SRResNet, create_model_from_config

        return SRResNet, create_model_from_config
    except ModuleNotFoundError:
        fallback = ROOT_DIR / "third_party_person1"
        if not fallback.is_dir():
            raise
        if str(fallback) not in sys.path:
            sys.path.insert(0, str(fallback))
        # Import from third_party_person1.src.models.srresnet directly
        from third_party_person1.src.models.srresnet import SRResNet, create_model_from_config

        return SRResNet, create_model_from_config


def find_existing_path(candidates: Iterable[Path | str], root: Optional[Path] = None) -> Optional[Path]:
    """Return the first existing path from candidates, resolved against root if relative."""
    base = root or ROOT_DIR
    for candidate in candidates:
        p = Path(candidate)
        resolved = p if p.is_absolute() else base / p
        if resolved.exists():
            return resolved
    return None


def get_default_config_path(root: Optional[Path] = None) -> Path:
    """Resolve the active SRGAN config (run 2 config preferred over stale snapshot)."""
    base = root or ROOT_DIR
    found = find_existing_path(["configs/srgan_run2.yaml", "params.yaml"], root=base)
    return found if found is not None else base / "params.yaml"


def get_srgan_checkpoint_path(root: Optional[Path] = None) -> Path:
    base = root or ROOT_DIR
    found = find_existing_path(["checkpoints/srgan_generator_best.pt"], root=base)
    return found if found is not None else base / "checkpoints/srgan_generator_best.pt"


def get_baseline_checkpoint_path(root: Optional[Path] = None) -> Path:
    base = root or ROOT_DIR
    found = find_existing_path(
        ["checkpoints/srresnet_best.pt", "checkpoints/person1_baseline/srresnet_best.pt"],
        root=base,
    )
    return found if found is not None else base / "checkpoints/srresnet_best.pt"


def get_metrics_dir(root: Optional[Path] = None) -> Path:
    base = root or ROOT_DIR
    for rel in ("results/metrics", "metrics"):
        candidate = base / rel
        if any(
            (candidate / fname).exists()
            for fname in ("final_test_metrics.csv", "srgan_test_metrics.json", "comparison_report.json")
        ):
            return candidate
    return base / "metrics"
