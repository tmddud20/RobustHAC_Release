import importlib
from typing import Any


def exists(value: Any) -> bool:
    return value is not None


def default(value: Any, fallback: Any) -> Any:
    if exists(value):
        return value
    return fallback() if callable(fallback) else fallback


def get_obj_from_str(path: str, reload: bool = False):
    module_name, object_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    if reload:
        module = importlib.reload(module)
    return getattr(module, object_name)


def instantiate_from_config(config):
    if config is None:
        return None
    if isinstance(config, str):
        if config in {"__is_first_stage__", "__is_unconditional__"}:
            return None
        raise KeyError(f"Expected a config mapping, got string: {config}")
    if "target" not in config:
        raise KeyError("Expected config key 'target'")
    params = config.get("params", {})
    return get_obj_from_str(config["target"])(**params)
