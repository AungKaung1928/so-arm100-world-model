"""README quick start's '# N passed' equals the number of tests pytest collects."""
import pathlib, re, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_readme_test_count_matches_collection():
    (n,) = re.findall(r"python -m pytest -q tests +# (\d+) passed", (ROOT / "README.md").read_text())
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert sum("::" in line for line in out.splitlines()) == int(n)
