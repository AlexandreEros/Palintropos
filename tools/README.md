# Repository tooling

[`architecture/`](architecture/README.md) reads source text to generate the
[architecture snapshots](../docs/architecture/README.md); run
`python -m tools.architecture.generate --check` for freshness and
`python -m tools.architecture.export --out PATH` to export a combined report
and checksum-bearing ZIP. It needs the pinned Python/grimp/networkx toolchain,
not CUDA. Generated paths remain tool-owned; frozen snapshots are not
regenerated against current source.

[`held_suarez/`](held_suarez/README.md) contains evidence/recovery/reference tools for the
[HS experiment](../docs/held_suarez/README.md): reference extraction, run
comparison, mass budgets, tier-A evidence and compact climate fixtures.
`williamson/` measures shallow-water capsules against the
[Williamson suite](../docs/validation/williamson-suite.md)'s exact solutions and
converts NCAR's case 7 state; it runs on the CPU, except `linear_response.py`.
[`radiation/`](radiation/README.md) reduces and analyzes saved radiative runs.
[`colab/`](colab/README.md) contains the timing pilot and notebook builder.
[`spectral_gpu_viewer/`](spectral_gpu_viewer/README.md) checks, benchmarks and
compares the [GPU viewer](../src/tropoi/representation/visual/gpu_viewer/README.md)
(`tropoi viewer`) and holds its measurements.
[`ben2_gpu_viewer/`](ben2_gpu_viewer/README.md) is its temperature-map
prototype, a standalone experiment. Neither runs in CI, which has no GPU.
`browser_cdp.py` supports offline browser verification. These are developer
tools, separate from the installed `tropoi` CLI. Read their module usage
before writing output; preserve frozen inputs and production evidence.
