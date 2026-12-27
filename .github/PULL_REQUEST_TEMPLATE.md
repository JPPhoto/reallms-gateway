<!-- Thanks for contributing to reallms-gateway! Keep changes focused and
     scoped. Large changes (a new dependency, a new config knob, or a
     behavior change) should start with an issue first - see CONTRIBUTING.md. -->

## Summary

[What does this PR change, in one or two sentences?]

## Motivation

[Why is this change needed? Describe the use case.]

<!-- Resolves an open issue? Add a closing-keyword line so GitHub auto-closes it
when this PR is merged into `main` (auto-close only fires against the default
branch). Write the keyword and the issue number as plain text on their own
line, e.g. Closes #123 (replace 123 with your issue number). Recognized
keywords: Closes, Fixes, Resolves (and Closed, Fixed, Resolved). -->

## Tests

[How did you verify the change? Behavioral changes are expected to come with
tests. The suite never contacts a real backend, so write tests against fakes
or loopback sockets (see CONTRIBUTING.md).]

- [ ] Added or updated tests for the behavioral change
- [ ] `pytest -q` passes locally
- [ ] The `jscpd` duplication gate passes (0 clones)
- [ ] Every tracked file ends with a trailing newline

## Docs

- [ ] Updated README / `config.example.toml` if behavior or configuration
      changed

## Checklist

- [ ] Branch is from `main`
- [ ] No new runtime dependency added (or one was proposed in an issue first)
- [ ] The public face is still the two OpenAI endpoints (no backend
      management routes)
- [ ] CI is green
