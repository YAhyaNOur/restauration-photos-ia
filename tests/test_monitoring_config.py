"""Static tests for optional Prometheus/Grafana Compose configuration."""

import json
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_monitoring_profile_scrapes_existing_api_metrics():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    prometheus = yaml.safe_load((ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text(encoding="utf-8"))
    alerts = yaml.safe_load((ROOT / "monitoring" / "prometheus" / "alerts.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert "mlflow_data" in compose["volumes"]
    assert "monitoring" in services["prometheus"]["profiles"]
    assert "monitoring" in services["grafana"]["profiles"]
    assert prometheus["scrape_configs"][0]["static_configs"][0]["targets"] == ["backend:8000"]
    assert prometheus["scrape_configs"][0]["metrics_path"] == "/metrics"
    assert prometheus["rule_files"] == ["/etc/prometheus/alerts.yml"]
    rule_names = {rule["alert"] for group in alerts["groups"] for rule in group["rules"]}
    assert {"SRGANAPITargetDown", "SRGANAPIUnhealthy", "SRGANInferenceLatencyHigh"} <= rule_names
    latency_alert = next(
        rule for group in alerts["groups"] for rule in group["rules"] if rule["alert"] == "SRGANInferenceLatencyHigh"
    )
    assert "2000" in latency_alert["expr"]


def test_dashboard_uses_only_metrics_exposed_by_fastapi():
    source = (ROOT / "backend" / "app" / "main.py").read_text(encoding="utf-8")
    dashboard = json.loads(
        (ROOT / "monitoring" / "grafana" / "dashboards" / "srgan-monitoring.json").read_text(encoding="utf-8")
    )
    query_expressions = [target["expr"] for panel in dashboard["panels"] for target in panel["targets"]]
    used_metrics = {
        metric for expression in query_expressions for metric in re.findall(r"\bsrgan_[a-zA-Z0-9_]+", expression)
    }
    assert used_metrics
    for metric in used_metrics:
        assert metric in source
    assert not any(metric in " ".join(query_expressions).lower() for metric in ("psnr", "ssim", "lpips", "fid"))
