# poot-orchestrator UI

The web dashboard `poot-orchestrator serve` serves: an overview of spend and failures, runs with logs and results,
pods, run comparison, image builds and the serve target. It is a React + Vite app built into one self-contained HTML
file and embedded in the binary.

The page reads the orchestrator's SQLite state DB through JSON endpoints and only ever reads it, so it is safe to leave
open alongside an active `run`.

## Layout

Paths are from the repository root:

- `crates/poot-orchestrator/ui/src/` - the React sources: views, shared components, the API types and the URL state
- `crates/poot-orchestrator/ui/design/` - mockups, audit screenshots and the committed screen set
- `crates/poot-orchestrator/src/dashboard.html` - the built bundle, committed and embedded with `include_str!`

## Build and check

From the repository root:

```sh
just dashboard-build   # npm ci, UI tests, tsc, Vite single-file bundle
just dashboard-check   # self-test, UI tests and staleness check
```

`just dashboard-build` rebuilds `crates/poot-orchestrator/src/dashboard.html` from the sources in `ui/`. The bundle is
committed and must match the sources: `just dashboard-check` fails when `ui/` changed without a rebuild, and when the
committed `src/dashboard.html` is stale.

## UI tests

`npm test` in `ui/` runs the component and unit tests; `just dashboard-check` runs them together with the staleness
check. The screenshots under `design/screens/` are committed; `npm run screens` regenerates them against the fixture
API.

## API payloads

The JSON the dashboard polls is documented in the header of `crates/poot-orchestrator/src/web.rs`: the state,
overview, log and results endpoints, and the fields each one adds.

## Full documentation

Pages and view state, the API payloads, derived facts, the design history and failure modes live in the private
project notes: Backstage `projects/poot/docs/crates/poot-orchestrator-ui.md`.
