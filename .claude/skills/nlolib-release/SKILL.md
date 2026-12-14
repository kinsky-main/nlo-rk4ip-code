---
name: nlolib-release
description: Release nlolib's bindings (Python wheels on PyPI, the MATLAB toolbox on GitHub releases and File Exchange, the Julia package) from their submodule repositories, including the core pin, version choice, tags and post-release checks. Use when asked to release, publish, tag, bump a version, cut a patch or minor release, clean up release tags, or find out why a release workflow did not publish.
---

# Release an nlolib binding

`docs/release_manual.md` is the reference, with one guide per binding (`python/docs/release.md`,
`matlab/docs/development.md`, `julia/docs/release.md`). Read the guide for the binding you are
releasing. This skill adds the order of work and the mistakes that have already happened.

Nothing is published from this repository. Each binding is released from its own repository:

- **Python and MATLAB:** by pushing a **bare version tag** (no `v`) there. **Pushing a tag
  publishes, and a PyPI version can never be reused**, so confirm the version and the commit with
  the user before pushing any tag. The user sometimes pushes tags themselves: ask.
- **Julia (`NonlinearOptics`, repository `NLOLib.jl`):** by merging a version change to `main`.
  `Register.yml` asks Registrator to register it and TagBot tags it afterwards. **Never push a
  Julia tag or comment `@JuliaRegistrator` by hand.** A registered version can never be reused
  either, so confirm the version with the user before merging. The package has no binaries of its
  own: the library is `nlolib_jll`, which Yggdrasil builds from a tagged core release.

## 1. Before choosing a version

- Look up what each registry already has, yanked and deleted versions included: PyPI, the GitHub
  releases of `nlolib-matlab` (File Exchange follows them), and the Julia General registry
  (`NonlinearOptics` and `nlolib_jll`). The new version must be higher than anything ever
  published there.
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

1. If the release includes a core change, set `CORE_REF` to the full SHA of the merged core
   commit. For a binding-only release leave `CORE_REF` as it is.
2. Bump the binding's own version: `pyproject.toml`, `VERSION` or `Project.toml`.
3. Check the README: it must show the current API with one short example that runs as written.
   Run it. Update examples and the user guide in the same change.
4. Open a pull request and wait for the binding's CI, which tests against the pinned core. Check
   that pull request's own runs with `gh pr checks <number> --repo kinsky-main/<binding-repo>`;
   do not tag on a red or unfinished run.
5. Python and MATLAB: merge, then tag the merge commit with the bare version and push the tag
   (after the user's confirmation). Julia: merging is the release; push no tag.

Julia needs two more things before step 4, because its library comes from Yggdrasil:

- If the release needs a newer core, the core must have a `v<version>` tag, and the Yggdrasil
  recipe (`N/nlolib/build_tarballs.jl` in `JuliaPackaging/Yggdrasil`) must be updated to it and
  merged, so that `nlolib_jll` has a build of that core in General.
- Move the `nlolib_jll` compat bound in `Project.toml` to that JLL version, and add the
  `## <version>` entry to `CHANGELOG.md`; it becomes the release notes.

`Register.yml` fails with "nlolib_jll has no known versions" while `nlolib_jll` is not yet in
General. That is the Yggdrasil pull request still waiting, not a fault in the package.

Build and test on andriy-pc when the laptop is busy; it has more cores and MATLAB R2025b.

## 4. After the tag or merge

- Python and MATLAB: watch the release workflow (`release-pypi.yml`, `release-mltbx.yml`) to the
  end. Find the run the tag started with
  `gh run list --repo kinsky-main/<binding-repo> --branch <tag> --limit 5` and pass its ID to
  `gh run watch <run-id> --repo kinsky-main/<binding-repo>`. Check the publish step actually
  ran; it has been skipped before while the build steps passed.
- Julia: check `Register.yml` on the merge commit, then the pull request Registrator opens on
  `JuliaRegistries/General` (a new package waits three days; any comment without `[noblock]`
  stops the auto-merge). TagBot creates the `v<version>` tag and the GitHub release once it merges.
- Confirm the new version is visible on the registry and installs in a scratch environment, and
  that one example runs from the installed package.
- Back in the core repository, move each released submodule to the exact released commit (the
  tag for Python and MATLAB, the merge commit for Julia) and commit the pointers:
  `git -C <submodule> fetch --tags && git -C <submodule> checkout <tag-or-sha>`. Do not use
  `git submodule update --remote`; it follows the branch and can record an unreleased commit.

## 5. Report

State for each binding: version released, core commit pinned, workflow result, and what was
verified from the registry. List anything left undone, such as tags not pushed, a workflow
still running, or a Yggdrasil or General pull request still open.
