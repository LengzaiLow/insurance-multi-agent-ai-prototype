"""Gateway settings, read from ``OPSLAB_GATEWAY_*`` and related variables.

Everything is local: the gateway binds to 127.0.0.1. Every URL it links to (portals, the
claims report viewer, the claims adapter) must be http(s) on ``localhost`` or ``127.0.0.1``.
Links are therefore built only from this trusted registry plus validated IDs, never from
model output.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1"})


def local_url(value: str) -> str:
    value = value.strip().rstrip("/")
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or parts.hostname not in LOCAL_HOSTS:
        raise ValueError(f"must be an http(s) URL on localhost or 127.0.0.1, got {value!r}")
    return value


class GatewaySettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    port: int = Field(default=7780, ge=1024, le=65535)
    # The existing Hermes3D Claims Adapter. None disables the Claims Review agent's forwarding.
    claims_adapter_url: str | None = "http://127.0.0.1:7770"
    business_portal_url: str = "http://localhost:8510"
    risk_portal_url: str = "http://localhost:8511"
    claims_viewer_url: str = "http://localhost:8502"
    # Browsers may only call the gateway from these origins (Hermes3D itself calls it server-side,
    # without an Origin header).
    allowed_origins: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")
    max_wait_seconds: float = Field(default=25.0, gt=0, le=60)
    max_events: int = Field(default=200, ge=1, le=1000)
    max_long_polls: int = Field(default=8, ge=1, le=64)
    claims_timeout_seconds: float = Field(default=290.0, gt=0, le=600)  # Hermes3D's proxy waits about 300 s

    @field_validator("claims_adapter_url")
    @classmethod
    def _adapter(cls, value: str | None) -> str | None:
        return None if value is None else local_url(value)

    @field_validator("business_portal_url", "risk_portal_url", "claims_viewer_url")
    @classmethod
    def _links(cls, value: str) -> str:
        return local_url(value)

    @field_validator("allowed_origins")
    @classmethod
    def _origins(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(local_url(origin) for origin in value)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> GatewaySettings:
        env = os.environ if environ is None else environ
        values: dict = {}
        if env.get("OPSLAB_GATEWAY_PORT", "").strip():
            values["port"] = int(env["OPSLAB_GATEWAY_PORT"])
        if "OPSLAB_CLAIMS_ADAPTER_URL" in env:
            raw = env["OPSLAB_CLAIMS_ADAPTER_URL"].strip()
            values["claims_adapter_url"] = None if raw.lower() in ("", "off", "none") else raw
        for name, var in (("business_portal_url", "OPSLAB_BUSINESS_PORTAL_URL"),
                          ("risk_portal_url", "OPSLAB_RISK_PORTAL_URL"),
                          ("claims_viewer_url", "OPSLAB_CLAIMS_VIEWER_URL")):
            if env.get(var, "").strip():
                values[name] = env[var]
        if env.get("OPSLAB_GATEWAY_ALLOWED_ORIGINS", "").strip():
            values["allowed_origins"] = tuple(o for o in env["OPSLAB_GATEWAY_ALLOWED_ORIGINS"].split(",") if o.strip())
        return cls(**values)
