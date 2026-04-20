"""Configuration loader."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


@dataclass
class Config:
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        p = Path(path) if path else DEFAULT_CONFIG
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(raw=data)

    def get(self, *keys: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    @property
    def cameras(self) -> list[dict]:
        return list(self.raw.get("cameras", []))

    @property
    def server(self) -> dict:
        return dict(self.raw.get("server", {}))

    @property
    def models(self) -> dict:
        return dict(self.raw.get("models", {}))

    @property
    def agent(self) -> dict:
        return dict(self.raw.get("agent", {}))

    @property
    def storage(self) -> dict:
        return dict(self.raw.get("storage", {}))

    @property
    def audio(self) -> dict:
        return dict(self.raw.get("audio", {}))
