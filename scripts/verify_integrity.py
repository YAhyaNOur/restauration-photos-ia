"""Verify file SHA-256 integrity, checkpoint metadata, and experimental metrics consistency."""

import csv
import hashlib
import json
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest_path = PROJECT_ROOT / "logs" / "sha256_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    checked = 0
    mismatches = []
    for rel, info in manifest.items():
        fpath = PROJECT_ROOT / rel
        if not fpath.exists():
            mismatches.append(f"MISSING: {rel}")
            continue
        actual = sha256_file(fpath)
        if actual != info["sha256"]:
            mismatches.append(f"SHA256 MISMATCH: {rel}")
        checked += 1

    if mismatches:
        raise AssertionError("Integrity errors:\n" + "\n".join(mismatches))

    # Checkpoint metadata verification (lightweight state dict key/epoch check, no inference)
    srresnet_ckpt = torch.load(PROJECT_ROOT / "checkpoints" / "srresnet_best.pt", map_location="cpu", weights_only=False)
    srgan_best = torch.load(
        PROJECT_ROOT / "checkpoints" / "srgan_generator_best.pt", map_location="cpu", weights_only=False
    )
    srgan_last = torch.load(PROJECT_ROOT / "checkpoints" / "srgan_last.pt", map_location="cpu", weights_only=False)

    assert srresnet_ckpt["epoch"] == 10
    assert srgan_best["epoch"] == 18
    assert srgan_last["epoch"] == 20
    assert "model_state_dict" in srgan_best and "generator_state_dict" in srgan_best

    # Metrics consistency verification
    srgan_json = json.loads((PROJECT_ROOT / "results" / "metrics" / "srgan_test_metrics.json").read_text(encoding="utf-8"))
    comp_json = json.loads((PROJECT_ROOT / "results" / "metrics" / "comparison_report.json").read_text(encoding="utf-8"))
    prod_json = json.loads((PROJECT_ROOT / "configs" / "production_model.json").read_text(encoding="utf-8"))

    with (PROJECT_ROOT / "results" / "metrics" / "final_test_metrics.csv").open("r", encoding="utf-8") as f:
        csv_rows = {row["model"]: row for row in csv.DictReader(f)}

    assert abs(float(csv_rows["SRGAN"]["psnr"]) - srgan_json["psnr"]) < 1e-9
    assert abs(float(csv_rows["SRGAN"]["ssim"]) - srgan_json["ssim"]) < 1e-9
    assert abs(float(csv_rows["SRGAN"]["lpips"]) - srgan_json["lpips"]) < 1e-9
    assert abs(float(csv_rows["SRGAN"]["fid"]) - srgan_json["fid"]) < 1e-9
    assert abs(comp_json["srgan"]["psnr"] - srgan_json["psnr"]) < 1e-9
    assert abs(prod_json["metrics"]["test_psnr"] - srgan_json["psnr"]) < 1e-9

    print(
        f"INTEGRITY OK: {checked} preserved files matched SHA-256; "
        f"checkpoints epochs (10/18/20) & Run 2 test metrics consistent."
    )


if __name__ == "__main__":
    main()
