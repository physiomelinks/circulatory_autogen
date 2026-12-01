"""The release workflow has to keep matching PyPI's trusted publisher (issue #438).

Publishing is configured in two places that cannot see each other: this repository's workflow
file, and a *pending publisher* registered on PyPI against the four-tuple

    owner=physiomelinks  repo=circulatory_autogen  workflow=release.yml  environment=pypi

If the workflow is renamed, the environment is renamed or dropped, or `id-token: write` is
lost, the build still goes green and only the upload fails -- on the one run nobody can retry,
because a PyPI version can never be re-uploaded. Nothing else in the repository would notice,
so these assertions stand in for the feedback the first release will not give us.

They deliberately do not run anything: no build, no network, no upload. Whether the package
actually publishes can only be established by publishing it.
"""
import os
import pathlib
import re
import shutil
import subprocess

import pytest

from _pyproject import load_pyproject

yaml = pytest.importorskip("yaml")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"

#: Not a free choice -- PyPI's pending publisher names this exact file. See CONTRIBUTING.md.
RELEASE_WORKFLOW = WORKFLOW_DIR / "release.yml"

#: Likewise the environment the publishing job runs in.
PYPI_ENVIRONMENT = "pypi"


@pytest.fixture(scope="module")
def workflow():
    assert RELEASE_WORKFLOW.exists(), (
        "the release workflow must be %s exactly; PyPI's trusted publisher is bound to that "
        "filename" % RELEASE_WORKFLOW.relative_to(REPO_ROOT)
    )
    return yaml.safe_load(RELEASE_WORKFLOW.read_text(encoding="utf-8"))


def _triggers(workflow):
    # PyYAML reads the bare key `on` as the boolean True (YAML 1.1), which is why this is not
    # simply workflow["on"].
    return workflow.get("on", workflow.get(True))


@pytest.mark.unit
def test_release_workflow_triggers_on_version_tags(workflow):
    """A *glob* that matches version tags -- `startswith("v")` is satisfied by `verbose`."""
    tags = _triggers(workflow)["push"]["tags"]
    assert any(re.fullmatch(r"v[\d*\[].*", t) for t in tags), (
        "the release must be cut from a version-tag pattern such as 'v*', got %r" % (tags,)
    )


@pytest.mark.unit
def test_publish_job_uses_trusted_publishing(workflow):
    """OIDC, in the `pypi` environment, with no long-lived token anywhere."""
    jobs = workflow["jobs"]
    publishers = [
        job for job in jobs.values()
        if any("pypi-publish" in str(step.get("uses", "")) for step in job.get("steps", []))
    ]
    assert len(publishers) == 1, "expected exactly one job that publishes, got %d" % len(publishers)
    publish = publishers[0]

    assert publish.get("permissions", {}).get("id-token") == "write", (
        "trusted publishing needs `permissions: id-token: write` on the publishing job"
    )

    environment = publish.get("environment")
    name = environment.get("name") if isinstance(environment, dict) else environment
    assert name == PYPI_ENVIRONMENT, (
        "the publishing job must run in the environment %r that PyPI's publisher is "
        "registered against, got %r" % (PYPI_ENVIRONMENT, name)
    )

    step = next(s for s in publish["steps"] if "pypi-publish" in str(s.get("uses", "")))
    assert step["uses"].startswith("pypa/gh-action-pypi-publish@"), step["uses"]
    # A `with: password:` would mean a stored token, which is the thing being avoided.
    assert "password" not in step.get("with", {}), (
        "no API token: the upload credential comes from the OIDC exchange"
    )


@pytest.mark.unit
def test_no_pypi_token_secret_anywhere_in_the_workflows():
    """A token in any workflow would defeat the point of the OIDC setup.

    Both suffixes: GitHub reads `.yaml` as readily as `.yml`, so a `*.yml` sweep would have
    let a credential in through a filename.
    """
    offenders = []
    workflows = sorted(list(WORKFLOW_DIR.glob("*.yml")) + list(WORKFLOW_DIR.glob("*.yaml")))
    assert workflows, "no workflow files found at %s" % WORKFLOW_DIR
    for path in workflows:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if re.search(r"secrets\.[A-Z_]*PYPI[A-Z_]*", line):
                offenders.append("%s:%d: %s" % (path.name, lineno, line.strip()))
    assert not offenders, "PyPI credentials must not come from a stored secret:\n" + "\n".join(offenders)


@pytest.mark.unit
def test_workflow_builds_both_a_wheel_and_an_sdist(workflow):
    """`python -m build` with no flags, so the sdist is not quietly dropped."""
    runs = " ".join(
        step.get("run", "")
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
    )
    assert re.search(r"python -m build(?!\s+--(sdist|wheel))", runs), (
        "the build job must run `python -m build` (both distributions), got: %s" % runs
    )


def _version_check_step(workflow):
    """The step that compares the tag with pyproject's version, or None."""
    steps = [step for job in workflow["jobs"].values() for step in job.get("steps", [])]
    matches = [s for s in steps
               if "GITHUB_REF_NAME" in s.get("run", "") and "pyproject.toml" in s.get("run", "")]
    return matches[0] if len(matches) == 1 else None


def _run_version_check(script, tmp_path, tag, project_version):
    """Run the workflow's own shell against a pyproject.toml holding ``project_version``."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "libcuflynx"\nversion = "%s"\n' % project_version, encoding="utf-8")
    return subprocess.run(
        ["bash", "-c", script], cwd=str(tmp_path),
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GITHUB_REF_NAME": tag},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=60,
    )


@pytest.mark.unit
def test_workflow_has_exactly_one_tag_versus_version_step(workflow):
    """Guard the guard: the two tests below need a step to extract."""
    assert _version_check_step(workflow) is not None, (
        "the workflow must have exactly one step comparing the tag with `version` in "
        "pyproject.toml before building; a mismatched release cannot be corrected, because "
        "PyPI never accepts a version twice"
    )


@pytest.mark.unit
@pytest.mark.parametrize("tag,project_version,should_pass", [
    ("v0.4.0", "0.4.0", True),
    ("v0.4.0", "0.4.1", False),
    ("v1.0.0", "0.4.0", False),
])
def test_the_tag_versus_version_check_actually_refuses_a_mismatch(
        workflow, tmp_path, tag, project_version, should_pass):
    """Run the step's shell, rather than asserting two substrings appear in it.

    The previous version of this test asserted `"pyproject.toml" in runs and
    "GITHUB_REF_NAME" in runs`. Flip the `!=` to `==`, or delete the `exit 1`, and it stays
    green -- while the one check standing between a typo'd tag and an unfixable PyPI upload
    does nothing. Both of those mutations fail here.
    """
    script = _version_check_step(workflow)["run"]
    result = _run_version_check(script, tmp_path, tag, project_version)
    if should_pass:
        assert result.returncode == 0, result.stdout
    else:
        assert result.returncode != 0, (
            "the check accepted tag %s against pyproject version %s:\n%s"
            % (tag, project_version, result.stdout))
        assert project_version in result.stdout and tag.lstrip("v") in result.stdout, (
            "a refusal has to say which two versions disagreed:\n%s" % result.stdout)


@pytest.mark.unit
def test_the_tag_versus_version_check_reads_this_repository_s_real_version(workflow, tmp_path):
    """And it must agree with the version actually declared here, parsed its own way."""
    version = load_pyproject()["project"]["version"]
    script = _version_check_step(workflow)["run"]
    shutil.copy(str(REPO_ROOT / "pyproject.toml"), str(tmp_path / "pyproject.toml"))
    result = subprocess.run(
        ["bash", "-c", script], cwd=str(tmp_path),
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
             "GITHUB_REF_NAME": "v" + version},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=60,
    )
    assert result.returncode == 0, (
        "the workflow's own sed cannot read the version out of this pyproject.toml:\n%s"
        % result.stdout)


@pytest.mark.unit
def test_a_tag_also_creates_the_github_release(workflow):
    """PyPI is not the only place a release has to appear.

    Publishing to PyPI and stopping there is what left v0.4.1, v0.5.0 and v0.5.1 with no
    entry on the releases page -- the page people read to find out what changed between
    two versions they have installed.
    """
    job = workflow["jobs"]["github-release"]
    assert job["needs"] == "publish", (
        "gate it on the upload, not the build: a release announcing a version PyPI "
        "rejected points at something nobody can install"
    )
    assert job["permissions"] == {"contents": "write"}
    assert "refs/tags/v" in job["if"]
    run = " ".join(step.get("run", "") for step in job["steps"])
    assert "CHANGELOG.md" in run, "the notes should come from the changelog, not be invented"
    assert "--verify-tag" in run, "a typo'd ref must not invent a release"


@pytest.mark.unit
def test_release_procedure_is_documented():
    """Somewhere findable, and naming the parts that cannot be undone."""
    text = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "Making a release" in text
    # "0.6.0" as a literal now: it is the release the shims were removed in, which is
    # history rather than a value the code still carries.
    for needle in ("release.yml", PYPI_ENVIRONMENT, "trusted publishing", "pyproject.toml",
                   "0.6.0", "funcs_user"):
        assert needle in text, "CONTRIBUTING.md should mention %r in the release section" % needle
    assert re.search(r"never be (replaced|re-uploaded)", text), (
        "the docs must say a published PyPI version cannot be re-uploaded"
    )


def _index_wait_step(workflow):
    steps = [s for s in workflow["jobs"]["publish"]["steps"]
             if s.get("name") == "Wait for the index to serve it"]
    assert len(steps) == 1, "the publish job must wait for the index once"
    return steps[0]


def _run_index_wait(script, tmp_path, resolves_on_call):
    """Run the step's shell with a stub python3 whose pip finds the version only from call
    ``resolves_on_call`` on (never, if 0), and a sleep that returns at once."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    (bin_dir / "python3").write_text(
        '#!/bin/bash\necho "$*" >> "%s"\n[ %d -gt 0 ] && [ "$(wc -l < "%s")" -ge %d ]\n'
        % (calls, resolves_on_call, calls, resolves_on_call))
    (bin_dir / "sleep").write_text("#!/bin/bash\n")
    for stub in bin_dir.iterdir():
        stub.chmod(0o755)
    result = subprocess.run(
        ["bash", "-c", script], cwd=str(tmp_path),
        env={"PATH": "%s:%s" % (bin_dir, os.environ.get("PATH", "/usr/bin:/bin")),
             "GH_REF_NAME": "v1.2.3"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=60)
    return result, calls.read_text().splitlines() if calls.exists() else []


@pytest.mark.unit
def test_the_index_wait_polls_with_pip_until_pip_resolves_the_version(workflow, tmp_path):
    """pip resolves against the simple index, which serves a new version after the JSON API
    does, so the wait asks pip itself, with no cache, for exactly the tagged version."""
    result, calls = _run_index_wait(_index_wait_step(workflow)["run"], tmp_path, 3)
    assert result.returncode == 0, result.stdout
    assert len(calls) == 3
    for call in calls:
        assert call.startswith("-m pip download") and "--no-cache-dir" in call, call
        assert "libcuflynx==1.2.3" in call, call


@pytest.mark.unit
def test_the_index_wait_fails_when_pip_never_resolves_the_version(workflow, tmp_path):
    result, calls = _run_index_wait(_index_wait_step(workflow)["run"], tmp_path, 0)
    assert result.returncode != 0
    assert len(calls) == 40
    assert "still not serving it" in result.stdout
