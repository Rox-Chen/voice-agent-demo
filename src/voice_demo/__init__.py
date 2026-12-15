"""Local Mandarin WebCall."""

from importlib.metadata import version
from pathlib import Path
import tomllib


def _release():
    # A source checkout can shadow an older editable install.
    project = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if project.is_file():
        metadata = tomllib.loads(project.read_text(encoding="utf-8")).get("project", {})
        if metadata.get("name") == "voice-demo":
            return metadata["version"]
    return version("voice-demo")


__version__ = _release()
