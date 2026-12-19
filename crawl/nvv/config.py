"""Settings from config.toml: storage [paths] and model [models] locations."""
import tomllib
from pathlib import Path
from types import SimpleNamespace


def load_config(config_file):
    """SimpleNamespace(paths=..., models=...).

    [paths] values become absolute Paths; relative ones resolve against the config file's
    directory. A [models] value naming an existing file or directory becomes its absolute path
    (loaded offline); a path that does not exist (absolute, or starting with "/", "." or "~") is
    an error; anything else is kept as a Hugging Face id. Empty strings become None."""
    config_file = Path(config_file).resolve()
    with config_file.open("rb") as f:
        config = tomllib.load(f)

    def resolve(value):
        return (config_file.parent / Path(value).expanduser()).resolve()

    def model(value):
        if not value:
            return None
        path = resolve(value)
        if path.exists():
            return str(path)
        if Path(value).expanduser().is_absolute() or value.startswith(("/", "\\", ".", "~")):
            raise FileNotFoundError(f"{config_file}: model path not found: {value}")
        return value

    return SimpleNamespace(
        paths=SimpleNamespace(**{k: resolve(v) if v else None for k, v in config["paths"].items()}),
        models=SimpleNamespace(**{k: model(v) for k, v in config["models"].items()}),
    )
