"""Config loading and root paths.

Paths in the configs start with one of three roots, each set by a command-line flag, else an environment
variable, else a folder of this repository:

    ${data_root}       --data-root       FJTOK_DATA_ROOT       ./datasets
    ${output_root}     --output-root     FJTOK_OUTPUT_ROOT     ./outputs
    ${reference_root}  --reference-root  FJTOK_REFERENCE_ROOT  ./reference   (official repositories)
"""
from __future__ import annotations

import copy
import os
import os.path as osp
from types import SimpleNamespace

import yaml

PACKAGE_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))

_ROOT_ENV = {
    "data_root": ("FJTOK_DATA_ROOT", "datasets"),
    "output_root": ("FJTOK_OUTPUT_ROOT", "outputs"),
    "reference_root": ("FJTOK_REFERENCE_ROOT", "reference"),
}


def roots(**overrides) -> dict:
    """Resolve the three roots. Explicit override > env var > package-relative default."""
    out = {}
    for key, (env, default) in _ROOT_ENV.items():
        val = overrides.get(key) or os.environ.get(env) or osp.join(PACKAGE_ROOT, default)
        out[key] = osp.abspath(osp.expanduser(val))
    return out


def add_root_args(parser):
    """Attach --data-root/--output-root/--reference-root to an ArgumentParser."""
    for key, (env, default) in _ROOT_ENV.items():
        parser.add_argument(f"--{key.replace('_', '-')}", default=None,
                            help=f"${{{key}}} in configs (env {env}; default ./{default})")
    return parser


class Config(SimpleNamespace):
    """Attribute-accessible config; nested dicts become nested Config."""

    @staticmethod
    def _wrap(v):
        if isinstance(v, dict):
            return Config(**{k: Config._wrap(x) for k, x in v.items()})
        if isinstance(v, list):
            return [Config._wrap(x) for x in v]
        return v

    def to_dict(self):
        out = {}
        for k, v in self.__dict__.items():
            if isinstance(v, Config):
                out[k] = v.to_dict()
            elif isinstance(v, list):
                out[k] = [x.to_dict() if isinstance(x, Config) else x for x in v]
            else:
                out[k] = v
        return out

    def get(self, key, default=None):
        return self.__dict__.get(key, default)


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_dict(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base is not None:
        base_path = base if osp.isabs(base) else osp.join(osp.dirname(path), base)
        cfg = _deep_merge(_load_dict(base_path), cfg)
    return cfg


def _coerce(s: str):
    for cast in (int, float):
        try:
            return cast(s)
        except ValueError:
            pass
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    if s.lower() in ("none", "null"):
        return None
    if s.startswith("["):
        return yaml.safe_load(s)
    return s


def _apply_override(cfg: Config, dotted: str):
    """Apply one ``--set`` argument, e.g. ``tokenizer.train.max_epoch=1``. The key must exist."""
    key, _, val = dotted.partition("=")
    *parents, leaf = key.split(".")
    node = cfg
    for p in parents:
        node = getattr(node, p, None)
    if not isinstance(node, Config) or leaf not in node.__dict__:
        raise KeyError(f"--set {dotted}: the config has no key '{key}'")
    setattr(node, leaf, _coerce(val))


def _expand(node, rt: dict):
    """Substitute ${data_root} / ${output_root} / ${reference_root} in every string leaf."""
    if isinstance(node, dict):
        return {k: _expand(v, rt) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand(v, rt) for v in node]
    if isinstance(node, str):
        for key, val in rt.items():
            node = node.replace("${%s}" % key, val)
    return node


def load_config(path: str, overrides=None, **root_overrides) -> Config:
    """Load a YAML config: resolve ``_base_``, expand root markers, apply ``--set`` overrides."""
    if not osp.isabs(path):
        path = osp.join(PACKAGE_ROOT, path)
    rt = roots(**{k: v for k, v in root_overrides.items() if v})
    wrapped = Config._wrap(_expand(_load_dict(path), rt))
    wrapped._roots = rt                  # a plain dict, deliberately not wrapped
    for o in overrides or []:
        _apply_override(wrapped, o)
    return wrapped


def load_dataset_config(path, variant=None, **root_overrides) -> Config:
    """Load a dataset config, optionally deep-merging one of its declared ``variants``.

    Motion-X++ has two variants of the same clips: 52-joint whole-body (the top level of the file) and
    22-joint body-only (``variants.body22``, selected with ``--dataset-variant body22``).
    """
    cfg = load_config(path, **root_overrides)
    if variant:
        variants = cfg.get("variants")
        assert variants is not None and hasattr(variants, variant), (
            f"{path} declares no variant '{variant}'"
            + (f"; known: {sorted(variants.__dict__)}" if variants is not None else ""))
        merged = _deep_merge(cfg.to_dict(), getattr(variants, variant).to_dict())
        merged.pop("variants", None)
        rt = cfg._roots
        cfg = Config._wrap(merged)
        cfg._roots = rt
    return cfg


def load_experiment(config_path, dataset_path=None, overrides=None, dataset_variant=None,
                    **root_overrides) -> Config:
    """Load a tokenizer/generator config and attach its dataset config as ``cfg.data``.

    ``dataset_path`` overrides the config's own ``dataset_config`` key. The entry of ``per_dataset``
    for this dataset is merged into ``cfg.tokenizer``. ``overrides`` are applied last.
    """
    cfg = load_config(config_path, **root_overrides)
    ds = dataset_path or cfg.get("dataset_config")
    if ds:
        cfg.data = load_dataset_config(ds, dataset_variant, **root_overrides)
    per = cfg.get("per_dataset")
    if per is not None and hasattr(cfg, "data"):
        name = cfg.data.name
        assert hasattr(per, name), (
            f"{osp.basename(config_path)} has no per_dataset entry for '{name}'; known: "
            f"{sorted(per.__dict__)}")
        merged = _deep_merge(cfg.tokenizer.to_dict(), getattr(per, name).to_dict())
        cfg.tokenizer = Config._wrap(merged)
    for o in overrides or []:
        _apply_override(cfg, o)
    return cfg


def flat_opt(cfg: Config) -> SimpleNamespace:
    """Flatten ``cfg.data`` + ``cfg.tokenizer`` into the single flat ``opt`` namespace that the
    official baseline code expects (opt.joints_num, ...)."""
    opt = SimpleNamespace()
    for section in ("data", "tokenizer"):
        node = getattr(cfg, section, None)
        if node is not None:
            for k, v in node.__dict__.items():
                setattr(opt, k, v)
    return opt
