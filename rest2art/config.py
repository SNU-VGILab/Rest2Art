import os

from hydra.utils import instantiate as _hydra_instantiate
from omegaconf import DictConfig, OmegaConf

__all__ = ["load_config", "instantiate"]


def _env(key, default=None):
    if key in os.environ:
        return os.environ[key]
    if default is not None:
        return default
    raise KeyError(f"config references ${{env:{key}}} but {key} is not set "
                   "and no default was given")


def _register_resolvers() -> None:
    if not OmegaConf.has_resolver("env"):
        OmegaConf.register_new_resolver("env", _env)


def load_config(path: str, overrides: list[str] | None = None) -> DictConfig:
    _register_resolvers()
    cfg = OmegaConf.load(path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


def instantiate(config, *args, **kwargs):
    _register_resolvers()
    return _hydra_instantiate(config, *args, **kwargs)
