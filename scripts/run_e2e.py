"""Run Playwright with service endpoints from the canonical ForgeAI settings."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from forgeai.settings import get_settings


def main() -> int:
    settings = get_settings()
    environment = os.environ.copy()
    environment.update(
        {
            "API_HOST": settings.api_host,
            "API_PORT": str(settings.api_port),
            "WEB_HOST": settings.web_host,
            "WEB_BASE_URL": settings.web_base_url,
            "WEB_PORT": str(settings.web_port),
            "VITE_API_PROXY_TARGET": (f"http://{settings.api_host}:{settings.api_port}"),
        }
    )
    web_dir = Path(__file__).resolve().parents[1] / "web"
    result = subprocess.run(
        ["npx", "playwright", "test", *sys.argv[1:]],
        cwd=web_dir,
        env=environment,
        check=False,
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
