"""MLflow Model Registry lifecycle manager (Staging, Production, Archived) using existing artifacts."""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlflow
import torch
import yaml

from src.mlops.mlflow_standard import (
    STANDARD_EXPERIMENT,
    build_standard_params,
    build_standard_tags,
    build_standard_test_metrics,
    configure_mlflow,
    get_tracking_uri,
    log_pytorch_model_compat,
    validate_run_standard,
)
from src.mlops.paths import (
    ROOT_DIR,
    find_existing_path,
    get_baseline_checkpoint_path,
    get_default_config_path,
    get_metrics_dir,
    get_srgan_checkpoint_path,
    import_srresnet,
)

REGISTERED_MODEL_NAME = "SuperResolution_X4"
STAGE_NONE = "None"
STAGE_STAGING = "Staging"
STAGE_PRODUCTION = "Production"
STAGE_ARCHIVED = "Archived"


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_sr_model(checkpoint_path: Path, cfg: Dict[str, Any]):
    """Instantiate SRResNet generator and load weights from an existing checkpoint."""
    SRResNet, _ = import_srresnet()
    model_cfg = cfg.get("model", {})
    model = SRResNet(
        in_channels=model_cfg.get("num_channels", 3),
        out_channels=model_cfg.get("num_channels", 3),
        num_features=model_cfg.get("num_features", 64),
        num_blocks=model_cfg.get("num_blocks", 16),
        scale=model_cfg.get("scale", 4),
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint.get("generator_state_dict", checkpoint))
    model.load_state_dict(state_dict)
    model.eval()
    return model, checkpoint


def _load_comparison_metrics(metrics_dir: Path) -> Dict[str, Dict[str, float]]:
    """Load real test metrics (Bicubic, SRResNet, SRGAN) from existing exported files."""
    csv_path = metrics_dir / "final_test_metrics.csv"
    out: Dict[str, Dict[str, float]] = {}
    if csv_path.exists():
        for row in _read_csv(csv_path):
            name = row["model"]
            out[name] = {
                "psnr": float(row["psnr"]),
                "ssim": float(row["ssim"]),
                "lpips": float(row["lpips"]),
                "fid": float(row["fid"]),
            }
        return out

    comp_path = metrics_dir / "comparison_report.json"
    if comp_path.exists():
        comp = _load_json(comp_path)
        out["Bicubic"] = {k: float(comp["bicubic"][k]) for k in ("psnr", "ssim", "lpips", "fid")}
        base = comp["baseline_srresnet"]
        out["SRResNet"] = {
            "psnr": float(base["psnr"]),
            "ssim": float(base["ssim"]),
            "lpips": float(base["lpips"]) if base.get("lpips") is not None else None,
            "fid": float(base["fid"]) if base.get("fid") is not None else None,
        }
        out["SRGAN"] = {k: float(comp["srgan"][k]) for k in ("psnr", "ssim", "lpips", "fid")}
        return out

    raise FileNotFoundError(f"No evaluation metrics found in {metrics_dir}")


def _set_alias_safe(client, model_name: str, alias: str, version: str) -> None:
    if hasattr(client, "set_registered_model_alias"):
        client.set_registered_model_alias(name=model_name, alias=alias, version=str(version))


def _transition_stage_safe(client, model_name: str, version: str, stage: str, archive_existing: bool = False) -> None:
    if hasattr(client, "transition_model_version_stage"):
        client.transition_model_version_stage(
            name=model_name,
            version=str(version),
            stage=stage,
            archive_existing_versions=archive_existing,
        )


def log_standardized_runs(
    tracking_uri: Optional[str] = None,
    experiment_name: str = STANDARD_EXPERIMENT,
    root: Optional[Path] = None,
) -> Dict[str, str]:
    """Log Bicubic, SRResNet (baseline), and SRGAN (run 2) under the standardized MLflow schema.

    Uses only existing checkpoints, configurations, and metrics (no model re-training).
    """
    base = root or ROOT_DIR
    client = configure_mlflow(tracking_uri=tracking_uri, root=base)

    cfg_path = get_default_config_path(root=base)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    metrics_dir = get_metrics_dir(root=base)
    test_metrics = _load_comparison_metrics(metrics_dir)

    run_info_path = find_existing_path(["logs/run_info.json"], root=base)
    run_info = _load_json(run_info_path) if run_info_path else {}
    git_commit = run_info.get("git_commit")

    history_path = find_existing_path(["results/metrics/training_history.csv", "training_history.csv"], root=base)
    history = _read_csv(history_path) if history_path else []

    baseline_ckpt = get_baseline_checkpoint_path(root=base)
    srgan_ckpt = get_srgan_checkpoint_path(root=base)
    if not baseline_ckpt.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {baseline_ckpt}")
    if not srgan_ckpt.exists():
        raise FileNotFoundError(f"SRGAN checkpoint not found: {srgan_ckpt}")

    mlflow.set_experiment(experiment_name)
    dummy_input = torch.zeros(1, 3, 64, 64, dtype=torch.float32).numpy()

    run_ids: Dict[str, str] = {}

    # 1. Bicubic reference run
    bic = test_metrics["Bicubic"]
    bic_tags = build_standard_tags("bicubic", "Bicubic", "person1", "reference_baseline", git_commit)
    bic_params = build_standard_params(cfg, "Bicubic", model_family="bicubic")
    bic_metrics = build_standard_test_metrics(bic["psnr"], bic["ssim"], bic.get("lpips"), bic.get("fid"))
    validate_run_standard(bic_tags, bic_params, bic_metrics)
    with mlflow.start_run(run_name="bicubic_reference") as run:
        mlflow.set_tags(bic_tags)
        mlflow.log_params(bic_params)
        mlflow.log_metrics(bic_metrics)
        run_ids["bicubic"] = run.info.run_id

    # 2. SRResNet baseline run (Person 1)
    base_res = test_metrics["SRResNet"]
    base_model, base_ck = _load_sr_model(baseline_ckpt, cfg)
    base_cfg = dict(cfg)
    if isinstance(base_ck, dict) and isinstance(base_ck.get("config"), dict):
        base_cfg = base_ck["config"]
    base_tags = build_standard_tags(
        "srresnet",
        "SRResNet",
        "person1",
        "pretrained_checkpoint",
        git_commit,
        extra={"checkpoint_path": str(baseline_ckpt.relative_to(base).as_posix())},
    )
    base_params = build_standard_params(base_cfg, "SRResNet", model_family="srresnet")
    base_extra = {}
    if isinstance(base_ck, dict):
        if base_ck.get("epoch") is not None:
            base_extra["best_epoch"] = float(base_ck["epoch"])
        if base_ck.get("val_psnr") is not None:
            base_extra["best_val_psnr"] = float(base_ck["val_psnr"])
        if base_ck.get("val_ssim") is not None:
            base_extra["best_val_ssim"] = float(base_ck["val_ssim"])
    base_metrics = build_standard_test_metrics(
        base_res["psnr"],
        base_res["ssim"],
        base_res.get("lpips"),
        base_res.get("fid"),
        extra=base_extra,
    )
    validate_run_standard(
        base_tags,
        base_params,
        base_metrics,
        require_perceptual=(base_res.get("lpips") is not None),
    )
    with mlflow.start_run(run_name="srresnet_baseline_p1") as run:
        mlflow.set_tags(base_tags)
        mlflow.log_params(base_params)
        mlflow.log_metrics(base_metrics)
        mlflow.log_artifact(str(cfg_path), artifact_path="config")
        mlflow.log_artifact(str(baseline_ckpt), artifact_path="checkpoints")
        full_json = metrics_dir / "srresnet_test_metrics_full.json"
        if full_json.exists():
            mlflow.log_artifact(str(full_json), artifact_path="metrics")
        log_pytorch_model_compat(base_model, artifact_name="model", input_example=dummy_input)
        run_ids["srresnet"] = run.info.run_id

    # 3. SRGAN run 2 (Person 2)
    gan_res = test_metrics["SRGAN"]
    gan_model, gan_ck = _load_sr_model(srgan_ckpt, cfg)
    gan_tags = build_standard_tags(
        "srgan",
        "SRGAN",
        "person2",
        "pretrained_checkpoint",
        git_commit,
        extra={
            "session_name": run_info.get("session_name", "srgan_x4_run2"),
            "gpu_name": run_info.get("gpu_name", ""),
            "checkpoint_path": str(srgan_ckpt.relative_to(base).as_posix()),
        },
    )
    gan_params = build_standard_params(cfg, "SRGAN", model_family="srgan")
    gan_extra: Dict[str, float] = {}
    if isinstance(gan_ck, dict):
        if gan_ck.get("epoch") is not None:
            gan_extra["best_epoch"] = float(gan_ck["epoch"])
        if gan_ck.get("val_psnr") is not None:
            gan_extra["best_val_psnr"] = float(gan_ck["val_psnr"])
        if gan_ck.get("val_ssim") is not None:
            gan_extra["best_val_ssim"] = float(gan_ck["val_ssim"])
        if gan_ck.get("val_lpips") is not None:
            gan_extra["best_val_lpips"] = float(gan_ck["val_lpips"])
    if run_info.get("training_duration_seconds") is not None:
        gan_extra["training_duration_seconds"] = float(run_info["training_duration_seconds"])
    gan_metrics = build_standard_test_metrics(
        gan_res["psnr"],
        gan_res["ssim"],
        gan_res.get("lpips"),
        gan_res.get("fid"),
        extra=gan_extra,
    )
    validate_run_standard(gan_tags, gan_params, gan_metrics)
    with mlflow.start_run(run_name="srgan_run2_p2") as run:
        mlflow.set_tags(gan_tags)
        mlflow.log_params(gan_params)
        for row in history:
            step = int(float(row["epoch"]))
            step_metrics = {}
            for k, v in row.items():
                if k == "epoch":
                    continue
                try:
                    step_metrics[k] = float(v)
                except (TypeError, ValueError):
                    pass
            if step_metrics:
                mlflow.log_metrics(step_metrics, step=step)
        mlflow.log_metrics(gan_metrics)
        mlflow.log_artifact(str(cfg_path), artifact_path="config")
        mlflow.log_artifact(str(srgan_ckpt), artifact_path="checkpoints")
        for fname in ("srgan_test_metrics.json", "comparison_report.json", "final_test_metrics.csv"):
            fpath = metrics_dir / fname
            if fpath.exists():
                mlflow.log_artifact(str(fpath), artifact_path="metrics")
        figures_dir = base / "results/figures"
        if figures_dir.is_dir():
            mlflow.log_artifacts(str(figures_dir), artifact_path="plots")
        examples_dir = base / "results/images/test_examples"
        if examples_dir.is_dir():
            mlflow.log_artifacts(str(examples_dir), artifact_path="visual_samples")
        log_pytorch_model_compat(gan_model, artifact_name="model", input_example=dummy_input)
        run_ids["srgan"] = run.info.run_id

    _ = client
    return run_ids


def evaluate_promotion_gate(
    staging_metrics: Dict[str, float],
    production_metrics: Optional[Dict[str, float]],
    max_psnr_drop: float = 1.5,
) -> Tuple[bool, List[str], Dict[str, Optional[float]]]:
    """Decide whether a Staging model should be promoted to Production."""
    if not production_metrics:
        return True, ["No existing Production model: Staging promoted directly."], {}

    st_lpips = staging_metrics.get("test_lpips")
    pr_lpips = production_metrics.get("test_lpips")
    st_fid = staging_metrics.get("test_fid")
    pr_fid = production_metrics.get("test_fid")
    st_psnr = staging_metrics.get("test_psnr")
    pr_psnr = production_metrics.get("test_psnr")

    deltas = {
        "psnr_delta": (st_psnr - pr_psnr) if (st_psnr is not None and pr_psnr is not None) else None,
        "lpips_delta": (st_lpips - pr_lpips) if (st_lpips is not None and pr_lpips is not None) else None,
        "fid_delta": (st_fid - pr_fid) if (st_fid is not None and pr_fid is not None) else None,
    }

    reasons: List[str] = []
    lpips_ok = st_lpips is not None and pr_lpips is not None and st_lpips < pr_lpips
    fid_ok = st_fid is not None and pr_fid is not None and st_fid < pr_fid
    psnr_ok = deltas["psnr_delta"] is not None and deltas["psnr_delta"] >= -max_psnr_drop

    if lpips_ok:
        reasons.append(f"LPIPS improved: {pr_lpips:.4f} -> {st_lpips:.4f} (delta={deltas['lpips_delta']:+.4f})")
    else:
        reasons.append(f"LPIPS did not improve: prod={pr_lpips}, staging={st_lpips}")

    if fid_ok:
        reasons.append(f"FID improved: {pr_fid:.2f} -> {st_fid:.2f} (delta={deltas['fid_delta']:+.2f})")
    else:
        reasons.append(f"FID did not improve: prod={pr_fid}, staging={st_fid}")

    if psnr_ok:
        reasons.append(f"PSNR drop within guard ({deltas['psnr_delta']:+.2f} dB >= -{max_psnr_drop:.2f} dB)")
    else:
        reasons.append(f"PSNR drop exceeds guard ({deltas['psnr_delta']} dB < -{max_psnr_drop:.2f} dB)")

    approved = bool(lpips_ok and fid_ok and psnr_ok)
    return approved, reasons, deltas


def _write_production_pointer(
    root: Path,
    model_name: str,
    version: str,
    stage: str,
    run_id: str,
    checkpoint_path: str,
    metrics: Dict[str, float],
    tracking_uri: str,
    model_family: str,
) -> Path:
    """Persist the resolved Production model metadata for API consumption."""
    pointer = {
        "model_name": model_name,
        "version": str(version),
        "stage": stage,
        "alias": "production",
        "model_family": model_family,
        "mlflow_model_uri": f"models:/{model_name}/{stage}",
        "mlflow_version_uri": f"models:/{model_name}/{version}",
        "mlflow_run_id": run_id,
        "tracking_uri": tracking_uri,
        "checkpoint_path": checkpoint_path,
        "metrics": {
            "test_psnr": metrics.get("test_psnr"),
            "test_ssim": metrics.get("test_ssim"),
            "test_lpips": metrics.get("test_lpips"),
            "test_fid": metrics.get("test_fid"),
        },
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_path = root / "configs" / "production_model.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(pointer, indent=2), encoding="utf-8")
    return out_path


def setup_and_promote_registry(
    tracking_uri: Optional[str] = None,
    model_name: str = REGISTERED_MODEL_NAME,
    experiment_name: str = STANDARD_EXPERIMENT,
    max_psnr_drop: float = 1.5,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full idempotent registry setup: log runs, register v1 (Staging->Production), v2 (Staging->Production)."""
    base = root or ROOT_DIR
    uri = get_tracking_uri(tracking_uri=tracking_uri, root=base)
    client = configure_mlflow(tracking_uri=uri, root=base)

    run_ids = log_standardized_runs(tracking_uri=uri, experiment_name=experiment_name, root=base)

    baseline_ckpt = get_baseline_checkpoint_path(root=base).relative_to(base).as_posix()
    srgan_ckpt = get_srgan_checkpoint_path(root=base).relative_to(base).as_posix()

    # Register v1: SRResNet baseline -> Staging -> Production
    mv_v1 = mlflow.register_model(model_uri=f"runs:/{run_ids['srresnet']}/model", name=model_name)
    client.set_model_version_tag(model_name, mv_v1.version, "model_family", "srresnet")
    client.set_model_version_tag(model_name, mv_v1.version, "checkpoint_path", baseline_ckpt)
    _transition_stage_safe(client, model_name, mv_v1.version, STAGE_STAGING, archive_existing=False)
    _transition_stage_safe(client, model_name, mv_v1.version, STAGE_PRODUCTION, archive_existing=True)
    _set_alias_safe(client, model_name, "baseline", mv_v1.version)

    # Register v2: SRGAN run 2 -> Staging
    mv_v2 = mlflow.register_model(model_uri=f"runs:/{run_ids['srgan']}/model", name=model_name)
    client.set_model_version_tag(model_name, mv_v2.version, "model_family", "srgan")
    client.set_model_version_tag(model_name, mv_v2.version, "checkpoint_path", srgan_ckpt)
    _transition_stage_safe(client, model_name, mv_v2.version, STAGE_STAGING, archive_existing=False)
    _set_alias_safe(client, model_name, "staging", mv_v2.version)

    # Evaluate promotion gate: Staging (SRGAN) vs Production (SRResNet)
    v1_run = client.get_run(run_ids["srresnet"])
    v2_run = client.get_run(run_ids["srgan"])
    approved, reasons, deltas = evaluate_promotion_gate(
        staging_metrics=v2_run.data.metrics,
        production_metrics=v1_run.data.metrics,
        max_psnr_drop=max_psnr_drop,
    )

    if approved:
        _transition_stage_safe(client, model_name, mv_v2.version, STAGE_PRODUCTION, archive_existing=True)
        _set_alias_safe(client, model_name, "production", mv_v2.version)
        prod_version, prod_run, prod_ckpt, prod_family = mv_v2.version, v2_run, srgan_ckpt, "srgan"
    else:
        _set_alias_safe(client, model_name, "production", mv_v1.version)
        prod_version, prod_run, prod_ckpt, prod_family = mv_v1.version, v1_run, baseline_ckpt, "srresnet"

    pointer_path = _write_production_pointer(
        root=base,
        model_name=model_name,
        version=str(prod_version),
        stage=STAGE_PRODUCTION,
        run_id=prod_run.info.run_id,
        checkpoint_path=prod_ckpt,
        metrics=prod_run.data.metrics,
        tracking_uri=tracking_uri or "sqlite:///mlflow.db",
        model_family=prod_family,
    )

    versions_summary = []
    for mv in client.search_model_versions(f"name='{model_name}'"):
        versions_summary.append(
            {
                "version": mv.version,
                "current_stage": mv.current_stage,
                "run_id": mv.run_id,
                "model_family": mv.tags.get("model_family"),
                "checkpoint_path": mv.tags.get("checkpoint_path"),
            }
        )

    report = {
        "model_name": model_name,
        "experiment_name": experiment_name,
        "tracking_uri": uri,
        "runs": run_ids,
        "promotion_gate": {
            "approved": approved,
            "reasons": reasons,
            "deltas": deltas,
            "max_psnr_drop": max_psnr_drop,
        },
        "production_version": str(prod_version),
        "production_pointer": str(pointer_path.relative_to(base).as_posix()),
        "versions": sorted(versions_summary, key=lambda x: int(x["version"])),
    }

    report_path = base / "results" / "mlops" / "registry_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def get_registry_status(tracking_uri: Optional[str] = None, model_name: str = REGISTERED_MODEL_NAME) -> Dict[str, Any]:
    """Return current MLflow Model Registry state for the given model."""
    client = configure_mlflow(tracking_uri=tracking_uri)
    versions = []
    for mv in client.search_model_versions(f"name='{model_name}'"):
        versions.append(
            {
                "version": mv.version,
                "current_stage": mv.current_stage,
                "aliases": list(getattr(mv, "aliases", []) or []),
                "run_id": mv.run_id,
                "model_family": mv.tags.get("model_family"),
                "checkpoint_path": mv.tags.get("checkpoint_path"),
            }
        )
    return {"model_name": model_name, "versions": sorted(versions, key=lambda x: int(x["version"]))}


def main():
    parser = argparse.ArgumentParser(description="Manage MLflow Model Registry (Staging / Production)")
    parser.add_argument("--action", choices=["setup-and-promote", "status"], default="setup-and-promote")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--model-name", default=REGISTERED_MODEL_NAME)
    parser.add_argument("--experiment", default=STANDARD_EXPERIMENT)
    parser.add_argument("--max-psnr-drop", type=float, default=1.5)
    args = parser.parse_args()

    if args.action == "setup-and-promote":
        res = setup_and_promote_registry(
            tracking_uri=args.tracking_uri,
            model_name=args.model_name,
            experiment_name=args.experiment,
            max_psnr_drop=args.max_psnr_drop,
        )
    else:
        res = get_registry_status(tracking_uri=args.tracking_uri, model_name=args.model_name)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
