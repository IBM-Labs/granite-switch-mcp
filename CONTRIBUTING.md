# Contributing

Thank you for your interest in granite-switch-mcp. The project is maintained by a small team, and
we keep the contribution process deliberately light.

## Scope

The server is a thin MCP wrapper around a Granite Switch endpoint, and we prefer to keep it that
way. If you would like to propose a change, please open an issue first to discuss it before
writing any code.

We welcome:

- **Bug reports**, with a minimal reproduction: the endpoint type (vLLM version, or the hosted
  service), the model, the client, what you did, and the expected and actual result.
- **Reports of an endpoint the server cannot talk to**, with the output of
  `scripts/check_endpoint.py`.
- **Documentation fixes.**

Do not attach conversations, documents, keys or tokens you may not share.

## Setup

```bash
uv sync
```

## Testing and style

Run the tests and the linter before opening a pull request:

```bash
uv run pytest
uv run ruff check src scripts examples tests
```

Match the style of the surrounding code: keep changes small and focused, and follow the existing
naming and comment conventions. [AGENTS.md](AGENTS.md) lists the rules the code relies on, such as
never logging content and never returning keys.

## Submitting a change

1. Fork the repository and create a branch from `main`.
2. Sign off your commits (see [Legal](#legal) below).
3. Run the tests and the linter.
4. Open the pull request against `main` and describe what changed and why.

The maintainers use LGTM (Looks Good To Me) in review comments to indicate acceptance.

## Legal

Each source file must include a license header for the Apache Software License 2.0. Using the
SPDX format is the simplest approach, e.g.

```
# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0
```

We use the [Developer's Certificate of Origin 1.1 (DCO)](https://developercertificate.org/), the
same approach the Linux® Kernel
[community](https://elinux.org/Developer_Certificate_Of_Origin) uses, to manage code
contributions. By signing off on your commits you certify that you wrote the change, or otherwise
have the right to submit it under the project's license.

Git adds the sign-off trailer for you if you commit with `-s`:

```bash
git commit -s -m "your message"
```

Pull requests without a sign-off will fail the DCO check. By contributing, you agree that your
contributions are licensed under the project's [Apache-2.0](LICENSE) license.
