#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Inventory external artifacts in isolated venvs without executing their code."""

import argparse
import json
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from common import HERE, atomic_json

EXTERNALS = {
    "dymerge_lora": "https://zenodo.org/api/records/18058116",
    "dlora": "https://api.github.com/repos/LLMServe/dLoRA",
}


def inspect(url):
    request = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "asym-paper-probe"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        metadata = json.load(response)
    if urllib.parse.urlparse(url).hostname == "zenodo.org":
        return {
            "title": metadata["metadata"]["title"],
            "files": [
                {key: f.get(key) for key in ("key", "size", "checksum", "links")}
                for f in metadata.get("files", [])
            ],
            "links": metadata.get("links", {}),
        }
    return {
        field: metadata.get(field)
        for field in (
            "full_name",
            "description",
            "default_branch",
            "clone_url",
            "archived",
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", choices=EXTERNALS)
    args = parser.parse_args()
    if args.inspect:
        print(json.dumps(inspect(EXTERNALS[args.inspect])))
        return
    output = HERE / "ext_envs"
    output.mkdir(exist_ok=True)
    for name, url in EXTERNALS.items():
        env = output / name
        setup_start = __import__("time").monotonic()
        try:
            subprocess.run(
                [sys.executable, "-m", "venv", str(env)], check=True, timeout=1200
            )
            remaining = max(1.0, 1200 - (__import__("time").monotonic() - setup_start))
            result = subprocess.run(
                [str(env / "bin/python"), __file__, "--inspect", name],
                check=True,
                capture_output=True,
                text=True,
                timeout=remaining,
            )
            report = {
                "source": url,
                "status": "OK",
                "metadata": json.loads(result.stdout),
            }
        except (subprocess.SubprocessError, ValueError) as error:
            report = {"source": url, "status": "ERROR", "error": str(error)}
        atomic_json(Path(output) / f"{name}.json", report)


if __name__ == "__main__":
    main()
