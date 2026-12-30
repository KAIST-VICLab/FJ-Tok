"""Common interface of all tokenizers, the conversion between normalizations, and imports from the
official repositories.

Motion enters and leaves every tokenizer z-scored with the dataset statistics (``Mean.npy``,
``Std.npy``). Most tokenizers were trained with the statistics of the text-motion evaluator instead
(``mean.npy``, ``std.npy``), whose standard deviations of the root and contact channels are 25 times
smaller. ``NormalizationBridge`` converts between the two.
"""
from __future__ import annotations

import importlib
import os.path as osp
import sys

import numpy as np
import torch
import torch.nn as nn

_PACKAGE_ROOT = osp.dirname(osp.dirname(osp.dirname(osp.realpath(__file__))))


class MotionTokenizer(nn.Module):
    """Interface between the tokenizers and the generators of the controlled study."""

    is_discrete: bool = False
    #: for discrete tokenizers, the latent groups that share one ``latent_scale``
    scale_groups: tuple = ((0,),)

    def encode(self, motion, lengths=None):
        """[B, T, pose_dim] (dataset-normalized) -> latent [B, T', G, C]."""
        raise NotImplementedError

    def decode(self, latent, lengths=None):
        """latent [B, T', G, C] -> [B, T, pose_dim] (dataset-normalized)."""
        raise NotImplementedError

    def latent_shape(self, num_frames: int):
        """(latent_time, latent_joints_or_parts, channels) for a clip of ``num_frames`` frames."""
        raise NotImplementedError

    def freeze(self):
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self


class NormalizationBridge(nn.Module):
    """Exact per-channel affine map between two z-score conventions.

    ``to_other(x)``  : x in space A  -> the same raw motion expressed in space B
    ``to_ours(y)``   : y in space B  -> back to space A
    """

    def __init__(self, ours_mean, ours_std, other_mean, other_std, eps=1e-8):
        super().__init__()
        f = lambda a: torch.as_tensor(np.asarray(a)).float()
        self.register_buffer("mean_o", f(ours_mean), persistent=False)
        self.register_buffer("std_o", f(ours_std).clamp(min=eps), persistent=False)
        self.register_buffer("mean_t", f(other_mean), persistent=False)
        self.register_buffer("std_t", f(other_std).clamp(min=eps), persistent=False)

    @classmethod
    def from_dirs(cls, ours_dir, other_dir=None):
        """``ours_dir`` holds ``Mean.npy``/``Std.npy``, ``other_dir`` holds ``mean.npy``/``std.npy``.
        Without ``other_dir`` both spaces are the same."""
        ours = [np.load(osp.join(ours_dir, n)) for n in ("Mean.npy", "Std.npy")]
        other = ours if other_dir is None else [np.load(osp.join(other_dir, n))
                                                for n in ("mean.npy", "std.npy")]
        return cls(*ours, *other)

    @classmethod
    def identity(cls, pose_dim):
        """A no-op bridge, to inspect a model without the statistics of its dataset."""
        z, o = np.zeros(pose_dim), np.ones(pose_dim)
        return cls(z, o, z, o)

    def to_other(self, x):
        return (x * self.std_o + self.mean_o - self.mean_t) / self.std_t

    def to_ours(self, y):
        return (y * self.std_t + self.mean_t - self.mean_o) / self.std_o


def bridge_from_cfg(cfg) -> NormalizationBridge:
    """Bridge from the dataset statistics to the statistics the tokenizer is trained with. These are
    the dataset statistics as well if ``normalization_bridge`` is null."""
    br = cfg.tokenizer.get("normalization_bridge")
    if br is None:
        return NormalizationBridge.from_dirs(cfg.data.dataset_stats_dir)
    return NormalizationBridge.from_dirs(br.dataset_stats_dir, br.evaluator_stats_dir)


#: Top-level package names of the official repositories. ``models`` and ``data`` collide with this one.
_OFFICIAL_TOPLEVEL = ("models", "dataset", "data", "utils", "options", "src", "mld", "common")

#: Official modules per repository, so that re-entering ``official_namespace`` yields the same classes.
_OFFICIAL_MODULES: dict[str, dict] = {}


def official_root(reference_root: str, name: str) -> str:
    root = osp.join(reference_root, name)
    if not osp.isdir(root):
        raise FileNotFoundError(
            f"official repository '{name}' not found at {root}. Clone it there (see THIRD_PARTY.md) "
            f"or point --reference-root / FJTOK_REFERENCE_ROOT at the directory holding it.")
    return root


class official_namespace:
    """Context manager that lends the top-level import names to an official repository::

        with official_namespace(reference_root, "SALAD"):
            from models.vae.model import VAE

    On exit the official modules are cached and the modules of this package are restored.
    """

    #: Aliases that NumPy 1.24 removed and some official repositories still use.
    _NUMPY_ALIASES = {"float": float, "int": int, "bool": bool, "object": object, "str": str,
                      "complex": complex}

    def __init__(self, reference_root, name):
        self.root = official_root(reference_root, name)
        self.name = name
        self._ours = {}
        self._saved_path = None
        self._np_added = []

    def __enter__(self):
        for alias, builtin in self._NUMPY_ALIASES.items():
            if alias not in np.__dict__:      # not hasattr: that triggers NumPy's warning shim
                setattr(np, alias, builtin)
                self._np_added.append(alias)
        for mod_name in list(sys.modules):
            top = mod_name.split(".")[0]
            if top in _OFFICIAL_TOPLEVEL:
                self._ours[mod_name] = sys.modules.pop(mod_name)
        sys.modules.update(_OFFICIAL_MODULES.get(self.name, {}))
        # Some repositories have no models/__init__.py. Python would then prefer our models/ package
        # wherever it is on the path, so our root has to leave sys.path.
        self._saved_path = list(sys.path)
        sys.path[:] = [p for p in sys.path if osp.realpath(p or ".") != _PACKAGE_ROOT]
        sys.path.insert(0, self.root)
        return self.root

    def __exit__(self, *exc):
        cache = _OFFICIAL_MODULES.setdefault(self.name, {})
        for mod_name in list(sys.modules):
            top = mod_name.split(".")[0]
            if top in _OFFICIAL_TOPLEVEL and mod_name not in self._ours:
                cache[mod_name] = sys.modules.pop(mod_name)
        sys.modules.update(self._ours)
        sys.path[:] = self._saved_path
        for alias in self._np_added:
            delattr(np, alias)
        self._np_added.clear()
        return False


_CKPT_KEYS = ("model", "vae", "net", "vq_model", "state_dict")


def load_checkpoint(path: str, key=None):
    """Load a released checkpoint and return its state_dict, trying the known wrapper keys."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        return obj
    if key is not None:
        return obj[key]
    for k in _CKPT_KEYS:
        if k in obj and isinstance(obj[k], dict):
            return obj[k]
    return obj


def temporal_latent_len(num_frames: int, downsample: int = 4) -> int:
    """Latent time axis for a clip. Every tokenizer here except MLD downsamples time by 4."""
    assert num_frames % downsample == 0, (
        f"num_frames={num_frames} must be a multiple of the temporal downsampling factor {downsample}")
    return num_frames // downsample


ARCHS = ("t2m_gpt", "momask", "parco", "mogents", "mld", "salad", "motionhiflow", "fj_tok")


def build_tokenizer(cfg, ckpt: str | None = None, random_weights=False) -> MotionTokenizer:
    """Instantiate the tokenizer named by ``cfg.tokenizer.arch`` and load its weights.

    ``ckpt`` overrides ``cfg.tokenizer.checkpoint``. ``random_weights`` only builds the architecture.
    """
    arch = cfg.tokenizer.arch
    if arch not in ARCHS:
        raise ValueError(f"unknown tokenizer arch '{arch}'; known: {ARCHS}")
    if random_weights:
        ckpt = cfg.tokenizer.checkpoint = None
    elif not (ckpt or cfg.tokenizer.get("checkpoint")):
        raise ValueError(f"no released checkpoint of {arch} for {cfg.data.name}; pass --tokenizer-ckpt")
    return importlib.import_module(f"models.tokenizers.{arch}").build(cfg, ckpt)
