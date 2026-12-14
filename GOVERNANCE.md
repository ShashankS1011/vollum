# Governance

Vollum is small, so its rules are short.

## Roles

- **Maintainer.** Leads the project for now: sets the roadmap, reviews and
  merges pull requests, and cuts releases.
- **Triager.** Anyone with three merged pull requests can be invited to label
  issues, reproduce bugs and do first reviews.
- **Co-maintainer.** A triager who has done steady review work can be invited
  to merge and release. The aim is a second maintainer by mid-2027.

## Decisions

A change to the public API starts as a public issue with the `api` label and
stays open for at least a week, so anyone who depends on Vollum can say how it
affects them. The maintainer decides after that, and writes down why in the
issue.

Numerical correctness outranks everything else. A pull request that makes a
result less accurate is not merged, however much faster it is.

## Scope

Vollum prices vanilla options, inverts implied volatility, fits and checks
volatility surfaces, and draws them. Exotic payoffs, market-data feeds, trading
connections and graphical applications are out of scope. They make good
separate packages that depend on Vollum.
