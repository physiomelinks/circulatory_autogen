"""``branches.json`` says where pull requests go; the docs point to it instead of naming a base.

Reads files only.
"""
import json
import pathlib
import re

from _pyproject import load_pyproject

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
BRANCHES = json.loads((REPO_ROOT / "branches.json").read_text())
DOCS = ("CLAUDE.md", "CONTRIBUTING.md")


def _version(text):
    return tuple(int(part) for part in text.split("."))


def test_each_line_names_a_base_route_and_next_release():
    for line in ("fixes", "features"):
        entry = BRANCHES[line]
        assert set(entry) == {"about", "base", "route", "next_release"}, line
        assert re.fullmatch(r"\d+\.\d+\.\d+", entry["next_release"]), line
    assert BRANCHES["fixes"]["base"] != BRANCHES["features"]["base"]


def test_next_releases_are_ahead_of_the_current_version():
    current = _version(load_pyproject()["project"]["version"])
    assert _version(BRANCHES["fixes"]["next_release"]) > current
    assert _version(BRANCHES["features"]["next_release"]) > _version(BRANCHES["fixes"]["next_release"])


def test_docs_point_to_branches_json_and_name_no_base():
    for name in DOCS:
        text = (REPO_ROOT / name).read_text()
        assert "branches.json" in text, name
        for stale in ("PRs target `master`", "pull requests target `master`", "targeting its `master`",
                      "base=master"):
            assert stale not in text, f"{name} still says {stale!r}"


def test_ci_runs_on_pull_requests_to_every_base():
    """Every PR's base has CI, so no PR merges on a locally run suite alone."""
    workflow = (REPO_ROOT / ".github" / "workflows" / "tests.yml").read_text()
    pr_branches = re.search(r"pull_request:\s*\n\s*branches:\s*\[([^\]]*)\]", workflow).group(1)
    bases = {name.strip() for name in pr_branches.split(",")}
    for line in ("fixes", "features"):
        assert BRANCHES[line]["base"] in bases, line


def test_the_release_steps_say_to_bump_next_release():
    text = (REPO_ROOT / "CONTRIBUTING.md").read_text()
    before_tagging = text.split("### Before tagging", 1)[1].split("\n### ", 1)[0]
    assert "next_release" in before_tagging and "branches.json" in before_tagging
