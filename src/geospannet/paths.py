"""Portable path resolution for GeoSpanNet across local, Colab, RunPod, and generic servers.

Precedence (highest -> lowest):
  1. Explicit CLI overrides passed via `overrides`
  2. Environment variables (`GEOSPANNET_*`)
  3. Profile entry in `configs/paths.yaml` (or `--paths-config` / `GEOSPANNET_PATHS_CONFIG`)
  4. Built-in defaults anchored at `project_root`
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

ENV_VAR_MAP: dict[str, str] = {
    "project_root": "GEOSPANNET_ROOT",
    "storage_dir": "GEOSPANNET_STORAGE_DIR",
    "data_dir": "GEOSPANNET_DATA_DIR",
    "manifest": "GEOSPANNET_MANIFEST",
    "geocode_cache": "GEOSPANNET_GEOCODE_CACHE",
    "video_dir": "GEOSPANNET_VIDEO_DIR",
    "feature_dir": "GEOSPANNET_FEATURE_DIR",
    "cache_dir": "GEOSPANNET_CACHE_DIR",
    "run_dir": "GEOSPANNET_RUN_DIR",
    "log_dir": "GEOSPANNET_LOG_DIR",
    "config": "GEOSPANNET_CONFIG",
}

DEFAULT_TEMPLATES: dict[str, str] = {
    "storage_dir": "${PROJECT_ROOT}",
    "data_dir": "${STORAGE_DIR}/data",
    "manifest": "${DATA_DIR}/hf_geocoded.json",
    "geocode_cache": "${DATA_DIR}/geocode_cache.json",
    "video_dir": "",
    "feature_dir": "${DATA_DIR}/features_full",
    "cache_dir": "${STORAGE_DIR}/cache",
    "run_dir": "${STORAGE_DIR}/runs/full_v1",
    "log_dir": "${STORAGE_DIR}/runs/logs",
    "config": "${PROJECT_ROOT}/configs/default.yaml",
}


@dataclass(frozen=True)
class GeoSpanNetPaths:
    profile: str
    project_root: Path
    storage_dir: Path
    data_dir: Path
    manifest: Path
    geocode_cache: Path
    video_dir: Path | None
    feature_dir: Path
    cache_dir: Path
    run_dir: Path
    log_dir: Path
    config: Path
    paths_config: Path | None = None

    def ensure_dirs(self) -> None:
        for directory in (self.storage_dir, self.data_dir, self.feature_dir, self.cache_dir, self.run_dir, self.log_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, str | None]:
        return {
            "profile": self.profile,
            "paths_config": str(self.paths_config) if self.paths_config else None,
            "project_root": str(self.project_root),
            "storage_dir": str(self.storage_dir),
            "data_dir": str(self.data_dir),
            "manifest": str(self.manifest),
            "geocode_cache": str(self.geocode_cache),
            "video_dir": str(self.video_dir) if self.video_dir else None,
            "feature_dir": str(self.feature_dir),
            "cache_dir": str(self.cache_dir),
            "run_dir": str(self.run_dir),
            "log_dir": str(self.log_dir),
            "config": str(self.config),
        }


def detect_project_root(explicit_root: Path | str | None = None, env: Mapping[str, str] | None = None) -> Path:
    env_map = os.environ if env is None else env
    if explicit_root:
        return Path(explicit_root).expanduser().resolve()
    env_root = env_map.get(ENV_VAR_MAP["project_root"])
    if env_root:
        return Path(env_root).expanduser().resolve()
    # Walk up from this module (src/geospannet/paths.py -> repo root)
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "configs").is_dir() or (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd().resolve()


def _expand_template(raw: str, tokens: Mapping[str, str], env: Mapping[str, str]) -> str:
    text = str(raw).strip()
    if not text:
        return ""
    for key, val in tokens.items():
        text = text.replace(f"${{{key}}}", val)
    # Expand any remaining $ENV or ${ENV} against provided env mapping
    for k, v in env.items():
        text = text.replace(f"${{{k}}}", v)
    return os.path.expanduser(text)


def _to_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = base_dir / p
    return p.resolve()


def resolve_paths(
    profile: str | None = None,
    paths_config: Path | str | None = None,
    overrides: Mapping[str, Path | str | None] | None = None,
    project_root: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> GeoSpanNetPaths:
    """Resolve all project paths using CLI > env > YAML profile > defaults."""
    env_map = os.environ if env is None else env
    ov = dict(overrides or {})

    root = detect_project_root(explicit_root=project_root or ov.get("project_root"), env=env_map)

    cfg_path_raw = paths_config or env_map.get("GEOSPANNET_PATHS_CONFIG")
    if cfg_path_raw:
        cfg_path: Path | None = _to_path(os.path.expanduser(str(cfg_path_raw)), root)
    else:
        default_cfg = root / "configs" / "paths.yaml"
        cfg_path = default_cfg if default_cfg.is_file() else None

    yaml_data: dict[str, Any] = {}
    if cfg_path is not None and cfg_path.is_file():
        yaml_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    elif cfg_path_raw:
        raise FileNotFoundError(f"Paths config file not found: {cfg_path}")

    profiles = yaml_data.get("profiles", {}) or {}
    selected_profile = profile or env_map.get("GEOSPANNET_PROFILE") or yaml_data.get("default_profile", "local")
    if profiles and selected_profile not in profiles:
        valid = ", ".join(sorted(profiles.keys()))
        raise KeyError(f"Unknown path profile '{selected_profile}'. Available profiles: {valid}")
    profile_vals: dict[str, Any] = dict(profiles.get(selected_profile, {}) or {})

    def pick_raw(key: str) -> str:
        if ov.get(key) is not None and str(ov[key]).strip() != "":
            return str(ov[key])
        env_key = ENV_VAR_MAP[key]
        if env_map.get(env_key) is not None and str(env_map[env_key]).strip() != "":
            return str(env_map[env_key])
        if key in profile_vals and profile_vals[key] is not None:
            return str(profile_vals[key])
        return DEFAULT_TEMPLATES[key]

    tokens: dict[str, str] = {"PROJECT_ROOT": str(root)}

    storage_str = _expand_template(pick_raw("storage_dir"), tokens, env_map)
    storage_dir = _to_path(storage_str or str(root), root)
    tokens["STORAGE_DIR"] = str(storage_dir)

    data_str = _expand_template(pick_raw("data_dir"), tokens, env_map)
    data_dir = _to_path(data_str or str(storage_dir / "data"), root)
    tokens["DATA_DIR"] = str(data_dir)

    def resolve_field(key: str, optional: bool = False) -> Path | None:
        raw = _expand_template(pick_raw(key), tokens, env_map)
        if not raw:
            if optional:
                return None
            raw = _expand_template(DEFAULT_TEMPLATES[key], tokens, env_map)
        return _to_path(raw, root)

    manifest = resolve_field("manifest")
    geocode_cache = resolve_field("geocode_cache")
    video_dir = resolve_field("video_dir", optional=True)
    feature_dir = resolve_field("feature_dir")
    cache_dir = resolve_field("cache_dir")
    run_dir = resolve_field("run_dir")
    log_dir = resolve_field("log_dir")
    config = resolve_field("config")

    assert manifest and geocode_cache and feature_dir and cache_dir and run_dir and log_dir and config
    return GeoSpanNetPaths(
        profile=selected_profile,
        project_root=root,
        storage_dir=storage_dir,
        data_dir=data_dir,
        manifest=manifest,
        geocode_cache=geocode_cache,
        video_dir=video_dir,
        feature_dir=feature_dir,
        cache_dir=cache_dir,
        run_dir=run_dir,
        log_dir=log_dir,
        config=config,
        paths_config=cfg_path,
    )


def add_path_args(parser: argparse.ArgumentParser) -> None:
    """Register standard --paths-config and --profile flags on a CLI parser."""
    parser.add_argument(
        "--paths-config",
        type=Path,
        default=None,
        help="Path to YAML path profiles file (default: configs/paths.yaml or GEOSPANNET_PATHS_CONFIG).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Named path profile from paths.yaml (e.g. local, colab, runpod, server; or GEOSPANNET_PROFILE).",
    )
