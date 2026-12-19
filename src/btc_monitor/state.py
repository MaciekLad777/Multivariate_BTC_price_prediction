import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4


def model_run(state: Path) -> Path:
    return state / "training-runs" / uuid4().hex


def activate_model_run(state: Path, run: Path) -> None:
    relative = run.relative_to(state)
    with NamedTemporaryFile(dir=state, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_text(json.dumps({"run": relative.as_posix()}), encoding="utf-8")
        temp.replace(state / "active-models.json")
    finally:
        temp.unlink(missing_ok=True)


def active_model_run(state: Path) -> Path:
    path = state / "active-models.json"
    if not path.exists():
        raise FileNotFoundError("No active model run. Train models first.")
    relative = Path(json.loads(path.read_text(encoding="utf-8"))["run"])
    candidate = (state / relative).resolve()
    if not candidate.is_relative_to((state / "training-runs").resolve()):
        raise ValueError("Invalid active model directory")
    return candidate
