"""Unit and integration tests for Person 2 MLOps modules (Registry, Monitoring, API Resolver)."""

import csv
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
mlflow = pytest.importorskip("mlflow")
np = pytest.importorskip("numpy")
PIL_Image = pytest.importorskip("PIL.Image")
pytest.importorskip("scipy")
Image = PIL_Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.mlops.mlflow_standard import (
    build_standard_params,
    build_standard_tags,
    build_standard_test_metrics,
    validate_run_standard,
)
from src.mlops.monitoring import (
    InferenceMonitor,
    benchmark_inference,
    build_reference_profile,
    detect_data_drift,
    extract_image_features,
)
from src.mlops.paths import import_srresnet
from src.mlops.production_model import (
    get_production_model_info,
    get_production_model_path,
    load_production_model,
)
from src.mlops.registry import evaluate_promotion_gate, setup_and_promote_registry
from src.mlops.run_mlops import run_all
from src.models.mlflow_registry import (
    REGISTERED_MODEL_NAME,
    build_standard_params as build_registry_params,
    build_standard_tags as build_registry_tags,
    log_standardized_run,
    register_and_transition_model,
)
from mlflow.tracking import MlflowClient


def _make_sample_config():
    return {
        "degrade": {"scale": 4, "blur": 2.0, "noise": 15, "jpeg": 30},
        "model": {"scale": 4, "num_channels": 3, "num_features": 8, "num_blocks": 1},
        "train": {"seed": 42, "batch_size": 2, "epochs": 2, "lr": 1e-4, "repeat": 1},
        "srgan": {
            "generator_lr": 1e-4,
            "discriminator_lr": 5e-5,
            "batch_size": 2,
            "epochs": 2,
            "content_loss_weight": 0.006,
            "adversarial_loss_weight": 0.001,
            "pixel_loss_weight": 0.1,
            "warmup_epochs": 0,
            "select_metric": "val_lpips",
            "scheduler": {"enabled": True, "step_size": 1, "gamma": 0.1},
        },
    }


def _save_tiny_checkpoint(path: Path, cfg: dict, model_type: str):
    SRResNet, _ = import_srresnet()
    model = SRResNet(
        in_channels=3,
        out_channels=3,
        num_features=cfg["model"]["num_features"],
        num_blocks=cfg["model"]["num_blocks"],
        scale=cfg["model"]["scale"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": 2,
            "model_state_dict": model.state_dict(),
            "model_type": model_type,
            "val_psnr": 22.0,
            "val_ssim": 0.6,
            "val_lpips": 0.45,
            "config": cfg,
        },
        path,
    )


def test_mlflow_standard_schema():
    cfg = _make_sample_config()
    for family, name, author in [
        ("bicubic", "Bicubic", "person1"),
        ("srresnet", "SRResNet", "person1"),
        ("srgan", "SRGAN", "person2"),
    ]:
        tags = build_standard_tags(family, name, author)
        params = build_standard_params(cfg, name, model_family=family)
        metrics = build_standard_test_metrics(23.0, 0.55, 0.43, 194.0)
        validate_run_standard(tags, params, metrics)


def test_promotion_gate_rules():
    prod = {
        "test_psnr": 23.62,
        "test_ssim": 0.59,
        "test_lpips": 0.58,
        "test_fid": 220.5,
    }
    good_srgan = {
        "test_psnr": 22.97,
        "test_ssim": 0.54,
        "test_lpips": 0.43,
        "test_fid": 194.2,
    }
    ok, _, _ = evaluate_promotion_gate(good_srgan, prod, max_psnr_drop=1.5)
    assert ok is True

    bad_lpips = {
        "test_psnr": 23.5,
        "test_ssim": 0.59,
        "test_lpips": 0.65,
        "test_fid": 190.0,
    }
    ok_bad, _, _ = evaluate_promotion_gate(bad_lpips, prod, max_psnr_drop=1.5)
    assert ok_bad is False

    collapsed_psnr = {
        "test_psnr": 18.0,
        "test_ssim": 0.30,
        "test_lpips": 0.40,
        "test_fid": 180.0,
    }
    ok_psnr, _, _ = evaluate_promotion_gate(collapsed_psnr, prod, max_psnr_drop=1.5)
    assert ok_psnr is False

    no_incumbent, reasons, _ = evaluate_promotion_gate(good_srgan, None)
    assert no_incumbent is False
    assert any("No Production incumbent" in reason for reason in reasons)

    missing_metric = {**good_srgan, "test_fid": float("nan")}
    non_finite, reasons, _ = evaluate_promotion_gate(missing_metric, prod)
    assert non_finite is False
    assert any("missing or non-finite" in reason for reason in reasons)


def test_fresh_mlflow_option_preserves_existing_database(tmp_path: Path):
    db_file = tmp_path / "mlflow.db"
    db_file.write_bytes(b"existing-mlflow-db")

    with pytest.raises(FileExistsError, match="Refusing to delete existing MLflow database"):
        run_all(fresh=True, root=tmp_path)

    assert db_file.read_bytes() == b"existing-mlflow-db"


def test_registry_promotion_and_api_resolver(tmp_path: Path, monkeypatch):
    cfg = _make_sample_config()
    (tmp_path / "configs").mkdir(parents=True)
    (tmp_path / "configs" / "srgan_run2.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    metrics_dir = tmp_path / "results" / "metrics"
    metrics_dir.mkdir(parents=True)
    with open(
        metrics_dir / "final_test_metrics.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["model", "psnr", "ssim", "lpips", "fid"])
        writer.writerow(["Bicubic", 22.71, 0.538, 0.770, 236.6])
        writer.writerow(["SRResNet", 23.62, 0.592, 0.583, 220.5])
        writer.writerow(["SRGAN", 22.97, 0.540, 0.433, 194.2])

    _save_tiny_checkpoint(tmp_path / "checkpoints" / "srresnet_best.pt", cfg, "srresnet")
    _save_tiny_checkpoint(tmp_path / "checkpoints" / "srgan_generator_best.pt", cfg, "srgan")
    monkeypatch.chdir(tmp_path)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    mlflow.create_experiment(
        "Test_Incumbent",
        artifact_location=(tmp_path / "artifacts" / "incumbent").as_uri(),
    )
    mlflow.create_experiment(
        "SR_Comparison",
        artifact_location=(tmp_path / "artifacts" / "comparison").as_uri(),
    )

    incumbent_checkpoint = tmp_path / "checkpoints" / "srresnet_best.pt"
    registry_cfg = {**cfg, "data": {"patch_size_lr": 16, "patch_size_hr": 64}}
    incumbent_run_id = log_standardized_run(
        experiment_name="Test_Incumbent",
        run_name="existing_production_champion",
        tags=build_registry_tags("srresnet", "Person 1", "test_incumbent", "Production"),
        params=build_registry_params("SRResNet", 1e-4, 2, 2, registry_cfg),
        metrics={
            "test_psnr": 23.62,
            "test_ssim": 0.59,
            "test_lpips": 0.58,
            "test_fid": 220.5,
        },
        checkpoint_path=incumbent_checkpoint,
        tracking_uri=tracking_uri,
    )
    incumbent = register_and_transition_model(
        run_id=incumbent_run_id,
        model_name=REGISTERED_MODEL_NAME,
        stage="Staging",
        version_tags={
            "checkpoint_path": "checkpoints/srresnet_best.pt",
            "model_family": "srresnet",
        },
        tracking_uri=tracking_uri,
    )
    fixture_registry = MlflowClient(tracking_uri=tracking_uri)
    fixture_registry.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias="production",
        version=incumbent["version"],
    )
    fixture_registry.transition_model_version_stage(
        name=REGISTERED_MODEL_NAME,
        version=incumbent["version"],
        stage="Production",
        archive_existing_versions=False,
    )

    no_approval_report = setup_and_promote_registry(
        tracking_uri=tracking_uri,
        root=tmp_path,
    )
    assert no_approval_report["promotion_gate"]["approved"] is True
    assert no_approval_report["promotion_gate"]["production_updated"] is False
    assert no_approval_report["production_version"] == incumbent["version"]
    assert not (tmp_path / "configs" / "production_model.json").exists()

    report = setup_and_promote_registry(
        tracking_uri=tracking_uri,
        root=tmp_path,
        approve_production=True,
    )

    assert report["promotion_gate"]["approved"] is True
    assert report["promotion_gate"]["production_updated"] is True
    assert report["production_version"] != incumbent["version"]
    stages = {str(v["version"]): v["current_stage"] for v in report["versions"]}
    assert stages[incumbent["version"]] == "Archived"
    assert stages[report["production_version"]] == "Production"

    info = get_production_model_info(tracking_uri=tracking_uri, root=tmp_path)
    assert info["model_family"] == "srgan"
    assert info["version"] == report["production_version"]
    production_path = get_production_model_path(
        tracking_uri=tracking_uri,
        root=tmp_path,
    )
    assert Path(production_path).name == "srgan_generator_best.pt"

    model, device, _ = load_production_model(tracking_uri=tracking_uri, root=tmp_path)
    with torch.no_grad():
        output = model(torch.zeros(1, 3, 16, 16, device=device))
    assert output.shape == (1, 3, 64, 64)

    # Also verify pointer fallback works when registry URI is inaccessible.
    pointer = tmp_path / "configs" / "production_model.json"
    assert pointer.exists()
    pointer_data = json.loads(pointer.read_text(encoding="utf-8"))
    assert pointer_data["checkpoint_path"] == "checkpoints/srgan_generator_best.pt"


def test_monitoring_latency_and_data_drift(tmp_path: Path):
    rng = np.random.default_rng(7)
    ref_imgs = [Image.fromarray(rng.integers(90, 170, size=(32, 32, 3), dtype=np.uint8)) for _ in range(40)]
    in_dist_imgs = [Image.fromarray(rng.integers(90, 170, size=(32, 32, 3), dtype=np.uint8)) for _ in range(25)]
    drifted_imgs = [Image.fromarray(rng.integers(10, 45, size=(32, 32, 3), dtype=np.uint8)) for _ in range(25)]

    profile = build_reference_profile(ref_imgs, out_path=tmp_path / "ref.json")
    in_report = detect_data_drift(
        profile,
        [extract_image_features(image) for image in in_dist_imgs],
    )
    assert in_report["drift_detected"] is False

    out_report = detect_data_drift(
        profile,
        [extract_image_features(image) for image in drifted_imgs],
    )
    assert out_report["drift_detected"] is True
    assert out_report["status"] == "ALERT"

    SRResNet, _ = import_srresnet()
    tiny = SRResNet(
        in_channels=3,
        out_channels=3,
        num_features=8,
        num_blocks=1,
        scale=4,
    )
    jsonl = tmp_path / "latency.jsonl"
    bench = benchmark_inference(
        tiny,
        in_dist_imgs[:4],
        torch.device("cpu"),
        warmup=1,
        sla_ms=2000.0,
        log_jsonl_path=jsonl,
    )
    assert bench["n_inferences"] == 4
    assert bench["sla_ok"] is True
    assert jsonl.exists()

    monitor = InferenceMonitor(
        log_jsonl_path=tmp_path / "live.jsonl",
        reference_profile_path=tmp_path / "ref.json",
    )
    out_img, record = monitor.observe(in_dist_imgs[0], lambda image: image)
    assert out_img.size == (32, 32)
    assert record["latency_ms"] >= 0.0
