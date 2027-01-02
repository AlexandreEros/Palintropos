# Architecture metrics: current

Descriptive graph measurements. No value is ranked as better or worse. Definitions are at the end; machine-readable values are in `metrics.json`.

## Module import graph

Nodes are analysed modules; a directed edge A -> B means A has at least one static import statement that resolves to module B. Two edge sets are measured:

* **all imports**: every static import statement, wherever it appears;
* **import-time**: only edges with at least one import statement at module scope (executed when the importing module is imported). Edges made only of function-scope or `if TYPE_CHECKING:` imports are dropped.

Edge counts by scope set: `function`: 310, `function+module`: 11, `function+type_checking`: 1, `module`: 559, `type_checking`: 6.

| Metric | all imports | import-time |
|---|---|---|
| Nodes \|V\| | 242 | 242 |
| Directed edges \|E\| | 887 | 570 |
| Density | 0.015209 | 0.009773 |
| Weakly connected components | 2 | 6 |
| WCC sizes | 240, 2 | 236, 2, 1, 1, 1, 1 |
| Strongly connected components | 233 | 242 |
| Nontrivial SCCs | 4 | 0 |
| Nontrivial SCC sizes | 5, 4, 2, 2 | - |
| Nodes in cycles | 13 | 0 |
| Fraction of nodes in cycles | 0.053719 | 0 |
| Sources (in-degree 0) | 9 | 62 |
| Sinks (out-degree 0) | 57 | 72 |
| Reciprocal pairs | 6 | 0 |
| Reciprocity | 0.013529 | 0 |
| In-degree min / median / max | 0 / 2 / 18 | 0 / 1 / 18 |
| In-degree mean | 3.665289 | 2.355372 |
| In-degree quartiles | 1, 2, 5 | 0, 1, 3 |
| In-degree zeros | 9 | 62 |
| Out-degree min / median / max | 0 / 2 / 39 | 0 / 1 / 19 |
| Out-degree mean | 3.665289 | 2.355372 |
| Out-degree quartiles | 1, 2, 5 | 0, 1, 3 |
| Out-degree zeros | 57 | 72 |
| Condensation nodes | 233 | 242 |
| Condensation edges | 847 | 570 |
| Condensation sources / sinks | 9 / 57 | 62 / 72 |
| Condensation longest path (edges) | 21 | 12 |

In-degree histogram (all imports) {degree: modules}: 0: 9, 1: 67, 2: 47, 3: 27, 4: 25, 5: 16, 6: 13, 7: 4, 8: 12, 9: 6, 10: 4, 11: 2, 12: 3, 13: 2, 16: 2, 17: 1, 18: 2

Out-degree histogram (all imports) {degree: modules}: 0: 57, 1: 42, 2: 34, 3: 18, 4: 19, 5: 15, 6: 9, 7: 12, 8: 6, 9: 5, 10: 8, 11: 6, 12: 3, 13: 2, 14: 1, 15: 1, 21: 2, 23: 1, 39: 1

**Top 10 fan-in (all imports)** (ties at cutoff: 3)

| Node | Degree |
|---|---|
| `tropoi.representation.visual.gpu_viewer.catalog` | 18 |
| `tropoi.spatial.truncation` | 18 |
| `tropoi.spatial.sigma_coordinate` | 17 |
| `tropoi.representation.archive.trop` | 16 |
| `tropoi.representation.visual.gpu_viewer.surfaces` | 16 |
| `tropoi.representation.visual.gpu_viewer.figures` | 13 |
| `tropoi.spatial.laplacian` | 13 |
| `tropoi.physics.constants` | 12 |
| `tropoi.representation.archive.schema` | 12 |
| `tropoi.run.invocation` | 12 |

**Top 10 fan-out (all imports)** (ties at cutoff: 3)

| Node | Degree |
|---|---|
| `tropoi.cli.main` | 39 |
| `tropoi.run.experiment.models` | 23 |
| `tropoi.representation.visual.gpu_viewer.window` | 21 |
| `tropoi.run.radiative.model` | 21 |
| `tropoi.representation.visual.gpu_viewer.pieces` | 15 |
| `tropoi.run.custom.execute` | 14 |
| `tropoi.representation.visual.viewer_fields` | 13 |
| `tropoi.run.radiative.experiment` | 13 |
| `tropoi.representation.archive.capsule` | 12 |
| `tropoi.representation.archive.viewer_manifest` | 12 |

**Nontrivial strongly connected components (all imports)**

1. (5 modules) `tropoi.representation.visual.gpu_viewer.columns`, `tropoi.representation.visual.gpu_viewer.engine`, `tropoi.representation.visual.gpu_viewer.kept`, `tropoi.representation.visual.gpu_viewer.planes`, `tropoi.representation.visual.gpu_viewer.transform`
2. (4 modules) `tropoi.physics.radiation.gray`, `tropoi.physics.radiation.kdist`, `tropoi.physics.radiation.native`, `tropoi.physics.radiation.scheme`
3. (2 modules) `tropoi.representation.visual.gpu_viewer.archive`, `tropoi.representation.visual.gpu_viewer.external`
4. (2 modules) `tropoi.representation.visual.viewer_atmosphere`, `tropoi.representation.visual.viewer_fields`

**Reciprocal pairs (all imports)**

* `tropoi.representation.visual.gpu_viewer.archive` <-> `tropoi.representation.visual.gpu_viewer.external`
* `tropoi.representation.visual.gpu_viewer.columns` <-> `tropoi.representation.visual.gpu_viewer.engine`
* `tropoi.representation.visual.gpu_viewer.engine` <-> `tropoi.representation.visual.gpu_viewer.kept`
* `tropoi.representation.visual.gpu_viewer.engine` <-> `tropoi.representation.visual.gpu_viewer.planes`
* `tropoi.representation.visual.gpu_viewer.engine` <-> `tropoi.representation.visual.gpu_viewer.transform`
* `tropoi.representation.visual.viewer_atmosphere` <-> `tropoi.representation.visual.viewer_fields`

## Package-aggregated import graph

Every module is mapped to its containing package (a package's `__init__` to the package itself) and parallel edges merged; edges inside one package are not self-loops but are counted separately: 400 module edges stay inside their package.

| Metric | packages |
|---|---|
| Nodes \|V\| | 33 |
| Directed edges \|E\| | 160 |
| Density | 0.151515 |
| Weakly connected components | 2 |
| WCC sizes | 31, 2 |
| Strongly connected components | 22 |
| Nontrivial SCCs | 5 |
| Nontrivial SCC sizes | 8, 2, 2, 2, 2 |
| Nodes in cycles | 16 |
| Fraction of nodes in cycles | 0.484848 |
| Sources (in-degree 0) | 2 |
| Sinks (out-degree 0) | 5 |
| Reciprocal pairs | 7 |
| Reciprocity | 0.0875 |
| In-degree min / median / max | 0 / 4 / 16 |
| In-degree mean | 4.848485 |
| In-degree quartiles | 2, 4, 7 |
| In-degree zeros | 2 |
| Out-degree min / median / max | 0 / 4 / 14 |
| Out-degree mean | 4.848485 |
| Out-degree quartiles | 1, 4, 8 |
| Out-degree zeros | 5 |
| Condensation nodes | 22 |
| Condensation edges | 63 |
| Condensation sources / sinks | 2 / 5 |
| Condensation longest path (edges) | 9 |

**Top 10 fan-in (packages)** (ties at cutoff: 3)

| Node | Degree |
|---|---|
| `tropoi.spatial` | 16 |
| `tropoi.temporal` | 12 |
| `tropoi.temporal.tendencies` | 11 |
| `tropoi.representation.archive` | 10 |
| `tropoi.spatial.grids` | 10 |
| `tropoi.run` | 9 |
| `tropoi.spatial.states` | 9 |
| `tropoi.physics` | 8 |
| `tropoi.numerics.native` | 7 |
| `tropoi.representation.visual` | 7 |

**Top 10 fan-out (packages)** (ties at cutoff: 2)

| Node | Degree |
|---|---|
| `tropoi.cli` | 14 |
| `tropoi.run.experiment` | 13 |
| `tropoi.run.custom` | 12 |
| `tropoi.representation.visual` | 10 |
| `tropoi.run.bve` | 10 |
| `tropoi.run.pe` | 10 |
| `tropoi.run.radiative` | 10 |
| `tropoi.run.swe` | 9 |
| `tropoi.temporal` | 8 |
| `tropoi.run` | 7 |

**Nontrivial SCCs (packages)**

1. `tropoi.run`, `tropoi.run.airless`, `tropoi.run.bve`, `tropoi.run.experiment`, `tropoi.run.held_suarez`, `tropoi.run.pe`, `tropoi.run.radiative`, `tropoi.run.swe`
2. `tropoi.representation.archive`, `tropoi.representation.visual`
3. `tropoi.spatial`, `tropoi.spatial.operators`
4. `tropoi.spatial.grids`, `tropoi.spatial.transforms`
5. `tropoi.temporal`, `tropoi.temporal.tendencies`

## Declared layer graph

The only part of this report that compares the code with an expectation. The layers below are declared in DEFAULT_LAYERS in tools/architecture/layers.py (top = most dependent), not inferred from the code: every package is assigned to the first layer whose prefix its name matches. All import edges between packages of different layers count, `TYPE_CHECKING`-only ones included; edges inside one layer are counted on the layer instead of becoming self-loops.

| Layer | Prefixes | Packages |
|---|---|---|
| `cli` | `tropoi.cli` | `tropoi.cli` |
| `run` | `tropoi.run` | `tropoi.run`, `tropoi.run.airless`, `tropoi.run.bve`, `tropoi.run.custom`, `tropoi.run.experiment`, `tropoi.run.held_suarez`, `tropoi.run.pe`, `tropoi.run.radiative`, `tropoi.run.swe` |
| `representation` | `tropoi.representation` | `tropoi.representation`, `tropoi.representation.archive`, `tropoi.representation.diagnostics`, `tropoi.representation.visual`, `tropoi.representation.visual.gpu_viewer` |
| `temporal` | `tropoi.temporal` | `tropoi.temporal`, `tropoi.temporal.native`, `tropoi.temporal.tendencies` |
| `spatial` | `tropoi.spatial` | `tropoi.spatial`, `tropoi.spatial.grids`, `tropoi.spatial.initialization`, `tropoi.spatial.native`, `tropoi.spatial.operators`, `tropoi.spatial.states`, `tropoi.spatial.terrain`, `tropoi.spatial.transforms`, `tropoi.spatial.transforms.cuda` |
| `physics` | `tropoi.physics` | `tropoi.physics`, `tropoi.physics.native`, `tropoi.physics.radiation` |
| `numerics` | `tropoi.numerics` | `tropoi.numerics`, `tropoi.numerics.native` |

Packages matched by no declared layer: `tropoi`.

| Metric | layers |
|---|---|
| Nodes \|V\| | 8 |
| Directed edges \|E\| | 18 |
| Density | 0.321429 |
| Weakly connected components | 1 |
| WCC sizes | 8 |
| Strongly connected components | 7 |
| Nontrivial SCCs | 1 |
| Nontrivial SCC sizes | 2 |
| Nodes in cycles | 2 |
| Fraction of nodes in cycles | 0.25 |
| Sources (in-degree 0) | 2 |
| Sinks (out-degree 0) | 1 |
| Reciprocal pairs | 1 |
| Reciprocity | 0.111111 |
| In-degree min / median / max | 0 / 2.5 / 5 |
| In-degree mean | 2.25 |
| In-degree quartiles | 0.75, 2.5, 3.25 |
| In-degree zeros | 2 |
| Out-degree min / median / max | 0 / 2.5 / 5 |
| Out-degree mean | 2.25 |
| Out-degree quartiles | 1, 2.5, 3 |
| Out-degree zeros | 1 |
| Condensation nodes | 7 |
| Condensation edges | 13 |
| Condensation sources / sinks | 2 / 1 |
| Condensation longest path (edges) | 5 |

**Edges against the declared order (layer violations)**

| From | To | Crosses | Module edges | `TYPE_CHECKING` only |
|---|---|---|---|---|
| `tropoi` | `tropoi.numerics` | unassigned -> numerics | 1 | no |
| `tropoi.spatial.initialization` | `tropoi.temporal.tendencies` | spatial -> temporal | 2 | yes |

Module-level import edges involved: 3.

## Class graph

* Classes: 357
* Classes in at least one `inherits` edge (drawn in `class-inheritance.mmd`): 48; with neither an analysed base nor an analysed subclass: 309
* `inherits` edges between analysed classes: 34
* `nests` edges (class defined in a class body): 0
* Bases outside the analysed package: `ArithmeticError` x1, `RuntimeError` x12, `UserWarning` x1, `ValueError` x27, `abc.ABC` x2, `collections.abc.Mapping` x1, `ctypes.Structure` x4, `enum.Enum` x2, `http.server.BaseHTTPRequestHandler` x1, `http.server.ThreadingHTTPServer` x1, `str` x2, `threading.Thread` x1, `typing.NamedTuple` x3, `typing.Protocol` x3

## Call graph

* Nodes (functions, methods, classes): 3681
* Edges by kind: `call` 2944, `constructor` 134, `instantiate` 851, `override` 33, `self` 941, `super` 6
* Call sites by resolution outcome: builtin 7412, external 5400, internal 6427, unresolved 8774

| Scoped graph | Roots | Depth | Nodes | Edges | Truncated nodes | Reachable (unbounded) |
|---|---|---|---|---|---|---|
| `calls/airless-mercury.mmd` | `tropoi.run.airless.config.mercury_vpw99`, `tropoi.run.airless.config.mercury_hayne_analogue`, `tropoi.run.airless.experiment.load_tier2` | 4 | 12 | 11 | 0 | 12 |
| `calls/cli-capsule-command.mmd` | `tropoi.cli.capsule._command` | 4 | 14 | 21 | 0 | 14 |
| `calls/cli-compact.mmd` | `tropoi.cli.main._cmd_compact` | 4 | 103 | 139 | 18 | 163 |
| `calls/cli-finalize.mmd` | `tropoi.cli.main._cmd_finalize` | 4 | 61 | 95 | 10 | 132 |
| `calls/cli-gen.mmd` | `tropoi.cli.main._cmd_gen` | 4 | 28 | 29 | 7 | 56 |
| `calls/cli-import-gcm.mmd` | `tropoi.cli.main._cmd_import_gcm` | 4 | 19 | 28 | 0 | 19 |
| `calls/cli-inspect.mmd` | `tropoi.cli.main._cmd_inspect` | 4 | 83 | 116 | 9 | 124 |
| `calls/cli-list-experiments.mmd` | `tropoi.cli.main._cmd_list_experiments` | 4 | 20 | 34 | 3 | 23 |
| `calls/cli-list-models.mmd` | `tropoi.cli.main._cmd_list_models` | 4 | 2 | 1 | 0 | 2 |
| `calls/cli-list-scenarios.mmd` | `tropoi.cli.main._cmd_list_scenarios` | 4 | 1 | 0 | 0 | 1 |
| `calls/cli-plot.mmd` | `tropoi.cli.main._cmd_plot` | 4 | 62 | 77 | 4 | 101 |
| `calls/cli-recompile.mmd` | `tropoi.cli.main._cmd_recompile` | 4 | 6 | 5 | 0 | 6 |
| `calls/cli-run-airless.mmd` | `tropoi.cli.main._cmd_run_airless` | 4 | 21 | 24 | 4 | 42 |
| `calls/cli-run-bve.mmd` | `tropoi.cli.main._cmd_run_bve` | 4 | 50 | 68 | 14 | 281 |
| `calls/cli-run-pe.mmd` | `tropoi.cli.main._cmd_run_pe` | 4 | 69 | 84 | 23 | 286 |
| `calls/cli-run-swe.mmd` | `tropoi.cli.main._cmd_run_swe` | 4 | 99 | 137 | 20 | 302 |
| `calls/cli-terrain-run-prepare.mmd` | `tropoi.cli.terrain.run_prepare` | 4 | 46 | 63 | 4 | 101 |
| `calls/cli-view.mmd` | `tropoi.cli.main._cmd_view` | 4 | 12 | 13 | 4 | 108 |
| `calls/cli-viewer.mmd` | `tropoi.cli.main._cmd_viewer` | 4 | 110 | 143 | 25 | 275 |
| `calls/custom-initial-states.mmd` | `tropoi.run.custom.execute.run_initial_state`, `tropoi.run.custom.presets.initial_state_from_preset`, `tropoi.run.custom.prepare.prepare_bve_state`, `tropoi.run.custom.prepare.prepare_swe_state` | 4 | 171 | 264 | 15 | 300 |
| `calls/experiment-from-python.mmd` | `tropoi.run.experiment.configure` | 4 | 20 | 34 | 1 | 22 |
| `calls/sky-hypothetical.mmd` | `tropoi.representation.visual.sky.write_sky_page`, `tropoi.representation.visual.sky.standalone_page` | 4 | 16 | 18 | 1 | 17 |
| `calls/sky-numpy-reference.mmd` | `tropoi.representation.visual.sky.radiance_table`, `tropoi.representation.visual.sky.star_path_column`, `tropoi.representation.visual.sky.optical_depth_diagnostic`, `tropoi.physics.column.thin_atmosphere_mass_kg`, `tropoi.physics.column.thin_atmosphere_surface_pressure_pa`, `tropoi.physics.rayleigh.composition_cross_section` | 4 | 11 | 8 | 0 | 11 |
| `calls/sky-saved-column.mmd` | `tropoi.temporal.simulation.Simulation.sky`, `tropoi.representation.archive.capsule.CapsuleStorage.sky`, `tropoi.representation.archive.held_suarez.HeldSuarezStorage.sky` | 4 | 35 | 39 | 2 | 37 |
| `calls/terrain-raster.mmd` | `tropoi.spatial.terrain.raster.read_elevation`, `tropoi.spatial.terrain.raster.encode_grey16` | 4 | 19 | 32 | 0 | 19 |

## Definitions

| Metric | Definition |
|---|---|
| `nodes` | \|V\|, the number of nodes (`G.number_of_nodes()`). |
| `edges` | \|E\|, the number of directed edges; parallel import statements between the same ordered pair count once (`G.number_of_edges()`). |
| `self_loops` | Edges u->u (`nx.number_of_selfloops`). Always 0 for the import graph, which drops a module importing itself. |
| `density` | \|E\| / (\|V\|(\|V\|-1)), the fraction of possible ordered pairs that are edges (`nx.density` for a DiGraph). |
| `weakly_connected_components` | Number of maximal node sets connected when edge direction is ignored (`nx.weakly_connected_components`); `sizes` lists their sizes, descending. |
| `strongly_connected_components` | Number of maximal node sets in which every node reaches every other along directed edges (`nx.strongly_connected_components`), singletons included. |
| `nontrivial_sccs` | SCCs with at least 2 nodes, or one node with a self-loop. Each is a set of mutually reachable nodes, i.e. a dependency cycle or union of cycles. Listed with sizes and members. |
| `nodes_in_cycles` | Nodes that belong to a nontrivial SCC (equivalently, lie on at least one directed cycle); `fraction` = count / \|V\|. |
| `in_degree / out_degree` | Per-node number of incoming / outgoing edges (fan-in / fan-out). Summary: min, max, mean (= \|E\|/\|V\| for both), median (`statistics.median`), quartiles (`statistics.quantiles(n=4, method='inclusive')`), count of zeros, and the full histogram {degree: node count}. |
| `top_fan_in / top_fan_out` | The 10 nodes with the highest in- / out-degree, ties broken by name; `ties_at_cutoff` gives how many nodes share the last listed value. |
| `sources / sinks` | Nodes with in-degree 0 / out-degree 0. |
| `reciprocal_pairs` | Unordered pairs {u, v} with both u->v and v->u. |
| `reciprocity` | Fraction of edges whose reverse edge also exists (`nx.overall_reciprocity`) = 2 x reciprocal_pairs / \|E\|. |
| `condensation` | The DAG obtained by contracting each SCC to one node (`nx.condensation`): its node and edge counts, source and sink counts, and `longest_path_edges`, the number of edges on a longest directed path in that DAG (`nx.dag_longest_path_length`). |
| `intra_package_module_edges` | Package graph only: module-level edges whose two modules map to the same package. They are counted here instead of becoming package self-loops. |
| `declared_by / declared / packages_by_layer / unassigned_packages` | Layer graph only: where the declaration came from (`DEFAULT_LAYERS` or `--layer`), the layers it gives (top first) with their package prefixes, the packages each one matched, and the packages no prefix matched. A declaration, not a measurement. |
| `upward_package_edges / modules_in_upward_edges` | Layer graph only: the package edges running from a lower declared layer to a higher one (the layer violations), each flagged `type_checking_only` when all its imports are under `if TYPE_CHECKING:`, and the total number of module-level import edges merged into them. Empty means every import edge points downward or stays inside a layer, i.e. the layer quotient graph is a DAG and the layers can be levelized. |
