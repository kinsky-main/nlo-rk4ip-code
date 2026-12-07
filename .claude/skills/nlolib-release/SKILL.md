---
name: nlolib-release
description: Release nlolib's bindings (Python wheels on PyPI, the MATLAB toolbox on GitHub releases and File Exchange, the Julia package) from their submodule repositories, including the core pin, version choice, tags and post-release checks. Use when asked to release, publish, tag, bump a version, cut a patch or minor release, clean up release tags, or find out why a release workflow did not publish.
---

# Release an nlolib binding

`docs/release_manual.md` is the reference, with one guide per binding (`python/docs/release.md`,
`matlab/docs/development.md`, `julia/docs/release.md`). Read the guide for the binding you are
releasing. This skill adds the order of work and the mistakes that have already happened.

Nothing is published from this repository. Each binding is released from its own repository by
pushing a **bare version tag** (no `v`) there. **Pushing a tag publishes, and a PyPI version can
never be reused**, so confirm the version and the commit with the user before pushing any tag. The
user sometimes pushes tags themselves: ask.

## 1. Before choosing a version

- Look up what each registry already has, yanked and deleted versions included: PyPI, the GitHub
  releases of `nlolib-matlab` (File Exchange follows them), and the Julia registry. The new version
  must be higher than anything ever published there.
- The bindings are versioned independently and do not match. MATLAB stays on its existing line
  (1.20.x at the time of writing) because File Exchange shows the highest version as the latest;
  do not reset it to match the others.
- List existing tags in the binding repository (`git tag --sort=-v:refname | head`). Stray tags
  have caused confusion before. Delete one only when asked.

## 2. Core first

1. Merge the core change. If the C API or behaviour changed, bump the core version with
   `python tools/release/check_versions.py --bump minor` (it rewrites `CMakeLists.txt` and
   `sbom.cdx.json` together). Never build a release with `-DBUMP_PATCH_ON_BUILD=ON`.
2. Run `python tools/check_api_parity.py`. The three bindings share one API vocabulary
   (`tests/api_surface.json`); a release that changes it changes all three.

## 3. Each binding

Work inside the submodule; it is its own repository.

1. Set `CORE_REF` to the full SHA of the merged core commit.
2. Bump the binding's own version: `pyproject.toml`, `VERSION` or `Project.toml`.
3. Check the README: it must show the current API with one short example that runs as written.
   Run it. Update examples and the user guide in the same change.
4. Open a pull request and wait for the binding's CI, which tests against the pinned core. Check
   it with `gh run list --repo kinsky-main/<binding-repo> --limit 5`; do not tag on a red or
   unfinished run.
5. Merge, then tag the merge commit with the bare version and push the tag (after the user's
   confirmation).

Build and test on andriy-pc when the laptop is busy; it has more cores and MATLAB R2025b.

## 4. After the tag

- Watch the release workflow (`release-pypi.yml`, `release-mltbx.yml`, `release-julia.yml`) to
  the end: `gh run watch --repo kinsky-main/<binding-repo>`. Check the publish step actually ran;
  it has been skipped before while the build steps passed.
- Confirm the new version is visible on the registry and installs in a scratch environment, and
  that one example runs from the installed package.
- Back in the core repository, move the submodule pointers and commit:
  `git submodule update --remote python matlab julia`.

## 5. Report

State for each binding: version released, core commit pinned, workflow result, and what was
verified from the registry. List anything left undone, such as tags not pushed or a workflow
still running.
