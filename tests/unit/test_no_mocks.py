"""
CI check that mock data, canned strings, or test doubles stay out of production code.
"""

from __future__ import annotations

import os
from pathlib import Path

FORBIDDEN_PATTERNS = [
    "RUN_CURRENT",
    "case-012",
    "case-027",
    "case-031",
    "flange",
    "custom warranty",
    "STUB_RESPONSES",
    "STUB_CITATIONS",
    "SAMPLE_FAILURES",
    "SAMPLE_DIFFS",
    "SAMPLE_RUNS",
]

PRODUCTION_DIRS = [
    Path("src/forgeai"),
    Path("api"),
    Path("web/src"),
]


def test_no_forbidden_strings_in_production():
    violations = []
    root = Path.cwd()

    for pdir in PRODUCTION_DIRS:
        full_dir = root / pdir
        if not full_dir.exists():
            continue
        for root_path, _, files in os.walk(full_dir):
            for file in files:
                if (
                    file.endswith((".py", ".ts", ".tsx", ".js", ".jsx"))
                    and not file.endswith(".test.tsx")
                    and not file.endswith(".test.ts")
                ):
                    file_path = Path(root_path) / file
                    content = file_path.read_text(encoding="utf-8", errors="ignore")
                    for pattern in FORBIDDEN_PATTERNS:
                        if pattern in content:
                            violations.append(
                                f"{file_path.relative_to(root)}: contains "
                                f"forbidden pattern '{pattern}'"
                            )

    assert not violations, f"Found {len(violations)} violations:\n" + "\n".join(violations)


def test_no_fixture_imports_in_production():
    violations = []
    root = Path.cwd()

    for pdir in PRODUCTION_DIRS:
        full_dir = root / pdir
        if not full_dir.exists():
            continue
        for root_path, _, files in os.walk(full_dir):
            for file in files:
                if (
                    file.endswith((".py", ".ts", ".tsx"))
                    and not file.endswith(".test.tsx")
                    and not file.endswith(".test.ts")
                ):
                    file_path = Path(root_path) / file
                    content = file_path.read_text(encoding="utf-8", errors="ignore")
                    if "tests.fixtures" in content or "from tests" in content:
                        violations.append(
                            f"{file_path.relative_to(root)}: production code imports from tests/"
                        )

    assert not violations, "\n".join(violations)
