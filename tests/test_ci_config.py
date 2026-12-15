"""Static checks for CI branch conditions and registry publication permissions."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_ghcr_publish_is_main_push_only_and_depends_on_ci():
    workflow_path = ROOT / ".github" / "workflows" / "ci-tests.yml"
    workflow = yaml.load(workflow_path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)

    publish = workflow["jobs"]["publish-ghcr"]
    assert publish["if"] == "github.event_name == 'push' && github.ref == 'refs/heads/main'"
    assert publish["needs"] == "docker-build"
    assert publish["permissions"]["packages"] == "write"
    assert workflow["jobs"]["docker-build"]["needs"] == "qualite"
    assert "pull_request" in workflow["on"]
    assert workflow["on"]["push"]["branches"] == ["**"]
    build_steps = workflow["jobs"]["docker-build"]["steps"]
    dockerfiles = {
        step.get("with", {}).get("file")
        for step in build_steps
        if step.get("uses", "").startswith("docker/build-push-action")
    }
    assert {"./Dockerfile.inference", "./Dockerfile.training", "./frontend/Dockerfile"} <= dockerfiles
    assert "./Dockerfile.inference" == next(
        step["with"]["file"]
        for step in workflow["jobs"]["publish-ghcr"]["steps"]
        if step.get("name") == "Publier l'image API"
    )


def test_ct_request_workflow_validates_and_never_runs_training():
    workflow_path = ROOT / ".github" / "workflows" / "ct-request.yml"
    text = workflow_path.read_text(encoding="utf-8")
    workflow = yaml.load(text, Loader=yaml.BaseLoader)

    assert "data/raw.dvc" in workflow["on"]["push"]["paths"]
    assert workflow["jobs"]["human-review"]["needs"] == "validate-request"
    assert workflow["jobs"]["human-review"]["environment"] == "ct-training-approval"
    assert "train_srgan.py" not in text
    assert "dvc repro" not in text


def test_docker_profiles_use_dedicated_safe_build_definitions():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    assert services["backend"]["build"]["dockerfile"] == "Dockerfile.inference"
    assert services["srgan-trainer"]["build"]["dockerfile"] == "Dockerfile.training"
    assert "training" in services["srgan-trainer"]["profiles"]
    assert services["srgan-trainer"].get("command") is None
    assert all(mount.endswith(":ro") for mount in services["srgan-trainer"]["volumes"])
    training_dockerfile = (ROOT / "Dockerfile.training").read_text(encoding="utf-8")
    assert '"--help"' in training_dockerfile
    assert "src.models.train_srgan" in training_dockerfile
