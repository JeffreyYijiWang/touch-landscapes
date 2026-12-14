# Contributing

Run the [synthetic example](README.md) first. Keep reproduction cases small enough to run without hardware, accounts or personal images.

## Design rules

- Keep serial I/O in the controller, geometric checks in the planner and interaction state in the UI. Keep the browser independent of motion control.
- Validate finite values, dimensions, units and reference frames at each file boundary. Preserve original inputs. A route change should produce a reviewable copy.
- Do not retry physical moves automatically. Cover timeout, disconnect, busy input and partial completion when changing playback.
- Keep native depth in floating point until export. Document any resampling and distinguish measured, estimated and synthetic fields.
- Keep `hand-landscape/` and the served viewer in `sites/touch-landscapes/public/landscape/` synchronized when changing shared logic. Preserve upstream notices. Avoid edits to bundled dependencies.
- Update [API contracts](docs/api.md) and [state diagrams](docs/architecture.md) when behavior changes. Document migration steps before changing saved formats.

## Test locally

Install the [Python dependencies](README.md#build-a-surface-from-scratch) and Node 24. From the repository root in Windows PowerShell run the following commands.

~~~powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest tests -q --tb=short
Push-Location dexarm
..\.venv\Scripts\python.exe -m unittest discover -s tests -q
Pop-Location
node tests/test_surface_maps.cjs
Push-Location sites/touch-landscapes
npm ci --ignore-scripts --no-fund --no-audit
npm test
Pop-Location
~~~

The [workflow](.github/workflows/tests.yml) exercises desktop code on Windows and browser logic on Linux. Three archive checks report skips when the corresponding private manifests are absent. The viewer harness uses real Three.js geometry with a simulated renderer. Verify changes to appearance in a WebGL browser too.

For an optional local API check, generate `outputs/demo`, configure the [site development environment](sites/touch-landscapes/PROJECT.md) with isolated local storage and start it on port 5186. From the site directory run `node tests/api-smoke.mjs`. This saves a synthetic image and replaces the local test account's layout. Keep it separate from production.

## Review checklist

Use a focused branch and a descriptive commit subject. Explain the behavior change, list the commands run and include a regression test. Report simulated and physical observations separately. Review the staged diff for generated files, device identifiers, credentials and personal data. See [security and privacy](SECURITY.md).
