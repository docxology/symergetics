"""Run the real example without touching the checkout's output directory."""

import json
from pathlib import Path
import subprocess
import sys


def test_visualization_demo_produces_batch_report_and_exports(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "visualization_demo.py"
    completed = subprocess.run(
        [sys.executable, "-I", str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    output = tmp_path / "output"
    report, = output.glob("visualization_report_*.txt")
    summary = report.read_text(encoding="utf-8")
    assert "- Successful: 5" in summary
    assert "- Failed: 0" in summary
    entries = [line.removeprefix("   - ") for line in summary.splitlines() if line.startswith("   - ")]
    assert len(entries) == 5
    rendered = {}
    for entry in entries:
        artifact = (tmp_path / entry).resolve(strict=True)
        relative = artifact.relative_to(tmp_path.resolve() / "output")
        assert artifact.is_file() and artifact.stat().st_size > 0
        rendered[relative.as_posix()] = artifact.read_text(encoding="utf-8")
    assert len(rendered) == 5
    tetrahedron = rendered["geometric/polyhedra/tetrahedron_ascii.txt"]
    assert "Vertices: 4" in tetrahedron and "/____" in tetrahedron.split("ASCII Art:")[1]
    assert "Vertices: 6" in rendered["geometric/polyhedra/octahedron_ascii.txt"]
    palindrome = rendered["numbers/palindromes/palindrome_pattern_121_ascii.txt"]
    assert "Number: 121" in palindrome and "Is Palindromic: True" in palindrome
    power = rendered["numbers/scheherazade/scheherazade_pattern_1001_power_2_ascii.txt"]
    assert "Scheherazade Number Analysis: 1001^2" in power
    fraction = rendered["mathematical/continued_fractions/continued_fraction_3.141593_terms_8_ascii.txt"]
    assert "Terms calculated: 8" in fraction
    assert (output / "ivm_lattice_size_3_ascii.txt").is_file()
    exports = json.loads((output / "demo_results.json").read_text(encoding="utf-8"))
    assert exports["experiment"] == "visualization_demo"
    text = (output / "demo_summary.txt").read_text(encoding="utf-8")
    assert json.loads(text[text.index("{"):]) == exports
