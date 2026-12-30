"""Exercise the suite's pre-checkout steps without a runner or network."""

import json
import shutil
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


def run_ffmpeg_step(tmp_path, ffmpeg=None):
    """Run the actual Bash step with no real sudo or package manager on PATH."""
    steps = SUITE.split("\n      - ")
    assert "        id: revisions\n" in steps[1]
    header, script = steps[2].split("        shell: bash\n        run: |\n")
    assert header == "name: Prepare FFmpeg for QuadMath\n"
    assert steps[3].startswith("uses: actions/checkout@")
    assert "sudo" not in "".join(steps[:2] + steps[3:])
    assert "--with-deps" not in SUITE and "install-deps" not in SUITE

    if not Path("/bin/bash").is_file():
        pytest.skip("The Ubuntu workflow uses Bash")
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("mktemp", "rm"):
        (tools / name).symlink_to(shutil.which(name))
    if ffmpeg:
        (tools / "ffmpeg").symlink_to(ffmpeg)
    # Record both privileged requests and inject an installation failure.
    record = r"""
    sudo() {
        printf '%s\n' "$*" >> "$RUNNER_TEMP/requests"
        [[ " $* " == *" update "* ]] || return 73
    }
    """
    result = subprocess.run(
        ["/bin/bash", "-c", record + dedent(script)],
        cwd=tmp_path,
        env={"PATH": str(tools), "RUNNER_TEMP": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert not list(tmp_path.glob("quadmath.*"))
    return result


def test_missing_ffmpeg_uses_only_ubuntu_and_propagates_install_failure(tmp_path):
    result = run_ffmpeg_step(tmp_path)
    assert result.returncode == 73, result.stderr
    apt = (
        "apt-get -o Dir::Etc::sourcelist=/etc/apt/sources.list.d/ubuntu.sources "
        "-o Dir::Etc::sourceparts=-"
    )
    assert (tmp_path / "requests").read_text().splitlines() == [
        f"-n {apt} -o APT::Get::List-Cleanup=0 update --error-on=any",
        f"-n DEBIAN_FRONTEND=noninteractive {apt} "
        "install -y --no-install-recommends --no-remove ffmpeg",
    ]


def test_present_ffmpeg_must_produce_an_mp4_without_installing(tmp_path):
    # An executable can report success without producing any encoded bytes.
    empty = tmp_path / "empty"
    empty.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$RUNNER_TEMP/args"\n')
    empty.chmod(0o700)
    result = run_ffmpeg_step(tmp_path, empty)
    assert result.returncode != 0
    args = (tmp_path / "args").read_text().splitlines()
    assert args[args.index("-c:v") + 1] == "libx264" and "mp4" in args
    assert not (tmp_path / "requests").exists()


def test_real_ffmpeg_encodes_without_installing(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("FFmpeg is provisioned by the full suite workflow")
    result = run_ffmpeg_step(tmp_path, ffmpeg)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "requests").exists()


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
