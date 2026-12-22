import tomllib
from pathlib import Path

def load_config() -> dict:
    path = Path(__file__).parent / "rocket.toml"

    with open(path, "rb") as f:
        return tomllib.load(f)