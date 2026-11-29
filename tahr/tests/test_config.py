"""Site configuration lookup: argument > environment > config file > default/error."""

from __future__ import annotations

import os

import pytest

from tahr import config
from tahr.cloudy import store


@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    path = tmp_path / "config.ini"
    monkeypatch.setenv("TAHR_CONFIG", str(path))
    for names in config.SETTINGS.values():
        for name in names:
            monkeypatch.delenv(name, raising=False)
    config.reset_cache()
    yield path
    config.reset_cache()


def test_precedence(cfg, monkeypatch):
    assert config.get_setting("cloudy", "grids") is None
    assert config.get_setting("cloudy", "grids", default="d") == "d"
    cfg.write_text("[cloudy]\ngrids = /from/file\n")
    config.reset_cache()
    assert config.get_setting("cloudy", "grids") == "/from/file"
    monkeypatch.setenv("TAHR_CLOUDY_GRIDS", "/from/env")
    assert config.get_setting("cloudy", "grids") == "/from/env"
    assert config.get_setting("cloudy", "grids", "/explicit") == "/explicit"


def test_require_setting_names_every_route(cfg):
    with pytest.raises(config.ConfigError) as err:
        config.require_setting("lsf", "cos_nuv_table", what="The COS NUV LSF table", argument="table")
    msg = str(err.value)
    assert "table=" in msg and "$TAHR_COS_NUV_LSF" in msg and "[lsf]" in msg and str(cfg) in msg


def test_config_path_default(monkeypatch, tmp_path):
    monkeypatch.delenv("TAHR_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert config.config_path() == tmp_path / "tahr" / "config.ini"


def test_grid_store_without_root(cfg, tmp_path):
    assert store.list_grids() == []
    with pytest.raises(config.ConfigError):
        store.grid_root()
    grid = tmp_path / "g" / "grid.npz"
    grid.parent.mkdir()
    grid.write_bytes(b"")
    assert store.resolve_grid(grid) == grid and store.resolve_grid(grid.parent) == grid
    with pytest.raises(FileNotFoundError, match="no grid root configured"):
        store.resolve_grid("missing")


def test_grid_store_with_root(cfg, tmp_path):
    root = tmp_path / "grids"
    (root / "a").mkdir(parents=True)
    (root / "a" / "grid.npz").write_bytes(b"")
    (root / "legacy").mkdir()
    (root / "legacy" / "old.npz").write_bytes(b"")
    cfg.write_text(f"[cloudy]\ngrids = {root}\n")
    config.reset_cache()
    assert store.grid_root() == root
    assert store.list_grids() == ["a", "legacy/old"]
    assert store.resolve_grid("a") == root / "a" / "grid.npz"
    assert store.resolve_grid("old") == root / "legacy" / "old.npz"


def test_protected_roots(cfg, tmp_path, monkeypatch):
    assert store.protected_roots() == () and store.protected_root_of(tmp_path) is None
    a, b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("TAHR_CLOUDY_PROTECT", os.pathsep.join([str(a), str(b)]))
    assert store.protected_root_of(a / "x" / "y") == a.resolve()
    assert store.protected_root_of(b) == b.resolve()
    assert store.protected_root_of(tmp_path / "c") is None


def test_cloudy_install_lookup(cfg, tmp_path):
    with pytest.raises(FileNotFoundError):
        store.cloudy_executable()
    exe = tmp_path / "cloudy.exe"
    exe.write_text("")
    data = tmp_path / "data"
    data.mkdir()
    cfg.write_text(f"[cloudy]\nexe = {exe}\ndata = {data}\n")
    config.reset_cache()
    assert store.cloudy_executable() == exe and store.cloudy_data_path() == data
    assert store.cloudy_executable(str(exe)) == exe
