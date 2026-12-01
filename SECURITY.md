# Security Policy

## Supported versions

`ser` is a Python package and CLI. Security fixes target the current default branch and the latest
published package line that is controlled by this repository.

Production PyPI publishing is currently blocked until ownership and trusted-publisher settings for
the `ser` distribution are verified.

## Reporting a vulnerability

Report suspected vulnerabilities privately by one of these paths:

1. Use GitHub private vulnerability reporting for `jsugg/ser` when it is available in the
   repository Security tab.
2. If private reporting is unavailable, email the maintainer listed in `pyproject.toml`.

Do not open a public issue with exploit details. Include affected versions, reproduction steps,
impact, and any relevant logs or proof-of-concept artifacts that do not expose secrets.

## Handling and disclosure

The maintainer triages reports, prepares a fix on a private branch when needed, and ships it as a
new patch tag with its Release page. Follow the tagging and Release page procedures in
[`docs/release-and-rollback.md`](docs/release-and-rollback.md), including the checks that both
package-index workflows are disabled and both publishing variables are unset. The TestPyPI
rehearsal and release evidence controls apply only once package-index publication is authorized.

If a released tag is unsafe, follow the bad-tag rollback in
[`docs/release-and-rollback.md`](docs/release-and-rollback.md); once packages are published to an
index, its yank/patched-release runbook applies.
