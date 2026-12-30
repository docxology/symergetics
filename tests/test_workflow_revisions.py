"""Exercise the pre-checkout selector without a runner, network or checkout."""

import json
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
SUITE = (WORKFLOWS / "suite.yml").read_text(encoding="utf-8")
DEFAULTS = {
    "quadmath": "65abab2d3c15fe3ad711feb2f83bdb8ea0136468",
    "symergetics": "e" * 40,
    "quadcraft": "c725af5b7886ac0eb7c16981790ad18bae7e040a",
}


def select(tmp_path, event, inputs):
    # Exercise the actual isolated Python step, including its file protocol.
    header, marker, rest = SUITE.partition(
        "        shell: python3 -I {0}\n        run: |\n"
    )
    assert marker and "uses:" not in header
    script, separator, _ = rest.partition("\n      - ")
    assert separator
    payload = tmp_path / "event.json"
    payload.write_text(json.dumps({"inputs": inputs}), encoding="utf-8")
    output = tmp_path / "output"
    result = subprocess.run(
        [sys.executable, "-I", "-c", dedent(script)],
        env={
            "GITHUB_EVENT_NAME": event,
            "GITHUB_EVENT_PATH": str(payload),
            "GITHUB_SHA": DEFAULTS["symergetics"],
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
        timeout=5,
    )
    return result, output.read_text(encoding="utf-8") if output.exists() else ""


@pytest.mark.parametrize("event", ["pull_request", "push", "schedule", "workflow_dispatch"])
def test_event_commit_and_pinned_siblings(tmp_path, event):
    value = "" if event == "workflow_dispatch" else "a" * 40
    result, output = select(tmp_path, event, {f"{name}_ref": value for name in DEFAULTS})
    assert result.returncode == 0, result.stderr
    assert dict(line.split("=") for line in output.splitlines()) == DEFAULTS


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"quadcraft": "c" * 40},
        {"quadmath": "a" * 40, "symergetics": "b" * 40, "quadcraft": "c" * 40},
    ],
)
def test_fixed_release_and_partial_override(tmp_path, overrides):
    selected = DEFAULTS | overrides
    inputs = {f"{name}_ref": sha.upper() for name, sha in overrides.items()}
    result, output = select(tmp_path, "workflow_dispatch", inputs)
    assert result.returncode == 0, result.stderr
    assert dict(line.split("=") for line in output.splitlines()) == selected


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("quadmath_ref", "main"),
        ("symergetics_ref", "refs/tags/1.4.0"),
        ("quadcraft_ref", "0123456"),
        ("symergetics_ref", "a" * 39 + "z"),
        ("quadcraft_ref", "f" * 41),
        ("quadmath_ref", "0" * 40),
        ("quadcraft_ref", "f" * 40 + "\nquadmath=" + "e" * 40),
        ("symergetics_ref", "a" * 40 + "\n"),
        ("quadcraft_ref", 123),
    ],
)
def test_invalid_selection_emits_no_revisions(tmp_path, key, value):
    result, output = select(tmp_path, "workflow_dispatch", {key: value})
    assert result.returncode != 0
    assert key in result.stderr
    assert not output


def test_suite_binds_requested_and_actual_commits():
    for name in DEFAULTS:
        selected = "${{ steps.revisions.outputs." + name + " }}"
        actual = "${{ steps." + name + ".outputs.commit }}"
        checkout = SUITE.split(f"        id: {name}\n", 1)[1].split("\n      - ", 1)[0]
        assert f"      {name}_ref:\n" in SUITE
        assert f"ref: {selected}" in checkout
        assert f"steps.{name}.outputs.commit != steps.revisions.outputs.{name}" in SUITE
        assert f"{name.upper()}_REF: {selected}" in SUITE
        assert f"{name.upper()}_REVISION: {actual}" in SUITE
        assert f'--{name}-ref "${name.upper()}_REF"' in SUITE
        assert f'--{name}-expected-revision "${name.upper()}_REVISION"' in SUITE
    assert "verify_suite.py --browser --require-clean" in SUITE


@pytest.mark.parametrize("filename", ["suite.yml", "verify.yml"])
def test_checkout_credentials_and_public_artifacts(filename):
    workflow = (WORKFLOWS / filename).read_text(encoding="utf-8")
    checkouts = workflow.split("      - uses: actions/checkout@")[1:]
    uploads = workflow.split("      - uses: actions/upload-artifact@")[1:]
    assert checkouts and uploads
    for step in checkouts:
        assert "persist-credentials: false" in step.split("\n      - ", 1)[0]
    for step in uploads:
        upload = step.split("\n      - ", 1)[0]
        assert "success()" in upload
        assert "github.event_name != 'pull_request'" in upload
        assert "github.ref == 'refs/heads/main'" in upload
        assert "retention-days: 7\n" in upload
        assert "browser-diagnostics" not in upload
