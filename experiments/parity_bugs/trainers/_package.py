"""Imports a whole upstream package (areal, trl, nemo_rl, openrlhf) as it was at one commit.

The package is exported with `git archive`, never checked out. Packages that are not installed here and
that the code under test never calls are replaced by empty stand-ins, named by the caller.
"""
import importlib
import importlib.abc
import importlib.machinery
import logging
import subprocess
import sys
import types
import typing
import warnings
from unittest.mock import MagicMock

import typing_extensions

from _common import CLONES, SRC, upstream


class _StandIns(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self):
        self.names = set()

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.names:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        module = types.ModuleType(spec.name)
        module.__path__ = []

        def getattr_(key, owner=spec.name):
            if key.startswith("__"):
                raise AttributeError(key)
            return MagicMock(name=f"{owner}.{key}")

        module.__getattr__ = getattr_
        return module

    def exec_module(self, module):
        pass


_FINDER = _StandIns()


def bare_package(name, tree):
    """Register a package whose submodules load from `tree` but whose own __init__.py is not run."""
    bare = types.ModuleType(name)
    bare.__path__ = [str(tree.joinpath(*name.split(".")))]
    sys.modules[name] = bare


def use_package(repo, package, sha, standins=(), skip_init=()):
    """Make `import <package>...` resolve to this commit, dropping any version imported before.

    skip_init names packages whose __init__.py is not run, because it imports unrelated parts of the project
    that do not work here. Their submodules still load from the exported tree.
    """
    tree = SRC / f"{repo}_pkg" / sha[:12]
    if not (tree / package).is_dir():
        tree.mkdir(parents=True, exist_ok=True)
        tar = subprocess.run(["git", "-C", str(CLONES / repo), "archive", sha, package], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(tree)], input=tar, check=True)
    for name in [m for m in sys.modules if m == package or m.startswith(package + ".")]:
        del sys.modules[name]
    sys.path[:] = [p for p in sys.path if f"{repo}_pkg" not in p]
    sys.path.insert(0, str(tree))
    _FINDER.names |= set(standins)
    if _FINDER not in sys.meta_path:
        sys.meta_path.append(_FINDER)
    for name in skip_init:
        bare_package(name, tree)
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    return importlib.import_module


def use_areal(sha, skip_init=()):
    return use_package("areal", "areal", sha, ("lark", "ray", "numba", "PIL", "openai"), skip_init)


def use_trl(sha, more=()):
    # Older TRL tests packages with a transformers helper that now returns a (bool, version) tuple, which is always
    # true. It therefore imports packages that are missing here, hence mergekit, llm_blender, weave and vllm.
    return use_package("trl", "trl", sha, ("pandas", "pyarrow", "datasets", "PIL", "mergekit", "llm_blender", "weave", *more))


def use_nemo(sha, gym_sha):
    """nemo_rl at `sha`, with the token-staging helpers of NeMo Gym at the commit that NeMo RL pins as a submodule."""
    typing.TypedDict = typing_extensions.TypedDict  # pydantic insists on this one below Python 3.12
    for name in ("digest", "routes"):
        upstream("gym", gym_sha, f"nemo_gym/token_id_capture/staging/{name}.py")
        sys.modules.pop(f"nemo_gym.token_id_capture.staging.{name}", None)
    for name in ("nemo_gym", "nemo_gym.token_id_capture", "nemo_gym.token_id_capture.staging"):
        bare_package(name, SRC / "gym" / gym_sha[:12])
    packages = ("", ".data", ".data_plane", ".distributed", ".telemetry", ".experience", ".models", ".models.generation", ".models.generation.vllm", ".utils")
    return use_package("nemorl", "nemo_rl", sha, ("ray", "uvicorn", "wandb", "mlflow", "swanlab", "datasets", "decord", "torchvision", "PIL"),
                       ["nemo_rl" + p for p in packages])
