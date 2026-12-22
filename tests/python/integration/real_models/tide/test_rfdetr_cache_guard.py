"""A cache miss must not write one rfdetr release's output under another's name.

Runs without the ``real-models`` extra, and is deliberately not marked
``real_models``, so the default suite gates it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from typing import NoReturn

import pytest
from real_predictions_cache import RFDETR_VERSION

from . import _rfdetr_predict


class _ModelRequestedError(Exception):
    pass


def _refuse_model(model_name: str) -> NoReturn:
    raise _ModelRequestedError(model_name)


def _predict(cache_path: Path) -> bytes:
    return _rfdetr_predict.predict_coco_val(
        model_name="nano",
        gt={"images": [], "categories": []},
        image_dir=cache_path.parent,
        cache_path=cache_path,
        progress=False,
    )


@pytest.fixture
def install(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setattr(_rfdetr_predict, "_instantiate_model", _refuse_model)
    return monkeypatch


@pytest.mark.parametrize("installed", ["0.0.0", None])
def test_miss_under_another_release_is_refused(
    install: pytest.MonkeyPatch, tmp_path: Path, installed: str | None
) -> None:
    install.setattr(_rfdetr_predict, "_installed_rfdetr_version", lambda: installed)
    cache_path = tmp_path / "miss.json"
    with pytest.raises(RuntimeError, match="just data-pull --only real-models"):
        _predict(cache_path)
    assert not cache_path.exists()


def test_hit_is_served_under_another_release(install: pytest.MonkeyPatch, tmp_path: Path) -> None:
    install.setattr(_rfdetr_predict, "_installed_rfdetr_version", lambda: "0.0.0")
    cache_path = tmp_path / "hit.json"
    cache_path.write_bytes(b"[]")
    assert _predict(cache_path) == b"[]"


def test_miss_under_the_generating_release_reaches_the_model(
    install: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install.setattr(_rfdetr_predict, "_installed_rfdetr_version", lambda: RFDETR_VERSION)
    coco_classes = ModuleType("rfdetr.assets.coco_classes")
    coco_classes.__dict__["COCO_CLASSES"] = {}
    for name in ("rfdetr", "rfdetr.assets"):
        install.setitem(sys.modules, name, ModuleType(name))
    install.setitem(sys.modules, coco_classes.__name__, coco_classes)
    with pytest.raises(_ModelRequestedError):
        _predict(tmp_path / "miss.json")
