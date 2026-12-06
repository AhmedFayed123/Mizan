
from pathlib import Path
import tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_config(filename: str = "config.toml") -> dict:
    """Load a TOML configuration file."""
    config_path = CONFIG_DIR / filename

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("rb") as file:
        return tomllib.load(file)
