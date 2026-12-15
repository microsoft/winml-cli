# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Check the explicit PR test shards against the repository's test inventory."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]


def test_ci_assigns_each_test_module_to_one_shard() -> None:
    workflow = ROOT / ".github" / "workflows" / "modelkit-ci.yml"
    matrix = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]["test"]["strategy"][
        "matrix"
    ]
    shards = matrix["include"]
    assert sorted(shard["group"] for shard in shards) == sorted(matrix["group"])
    paths = [(shard["group"], ROOT / path) for shard in shards for path in shard["paths"].split()]
    for group, path in paths:
        assert path.exists(), f"{group}: missing pytest path {path}"

    roots = [ROOT / "tests" / category for category in ("unit", "cli", "regression")]
    roots.extend((ROOT / "skills").glob("*/tests"))
    mismatches = {}
    for root in roots:
        for module in root.rglob("test_*.py"):
            # pytest excludes build during recursion, so CI must name it explicitly.
            owners = [
                group
                for group, path in paths
                if module.is_relative_to(path) and "build" not in module.relative_to(path).parts
            ]
            if len(owners) != 1:
                mismatches[module.relative_to(ROOT).as_posix()] = owners
    assert not mismatches, f"Expected one CI shard per test module: {mismatches}"
