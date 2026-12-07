
import json
from pathlib import Path


def section_paths(config, section):
    path = Path(config).resolve()
    section = json.loads(path.read_text(encoding="utf-8"))[section]
    return {key: path.parent / value for key, value in section.items()}
