# Architecture metrics: current

Descriptive graph measurements. No value is ranked as better or worse. Definitions are at the end; machine-readable values are in `metrics.json`.

## Module import graph

Nodes are analysed modules; a directed edge A -> B means A has at least one static import statement that resolves to module B. Two edge sets are measured:

* **all imports**: every static import statement, wherever it appears;
* **import-time**: only edges with at least one import statement at module scope (executed when the importing module is imported). Edges made only of function-scope or `if TYPE_CHECKING:` imports are dropped.

Edge counts by scope set: `function`: 251, `function+module`: 9, `function+type_checking`: 1, `module`: 365, `type_checking`: 6.

| Metric | all imports | import-time |
|---|---|---|
| Nodes \|V\| | 195 | 195 |
| Directed edges \|E\| | 632 | 374 |
| Density | 0.016706 | 0.009886 |
| Weakly connected components | 1 | 9 |
| WCC sizes | 195 | 180, 8, 1, 1, 1, 1, 1, 1, 1 |
| Strongly connected components | 191 | 195 |
| Nontrivial SCCs | 2 | 0 |
| Nontrivial SCC sizes | 4, 2 | - |
| Nodes in cycles | 6 | 0 |
| Fraction of nodes in cycles | 0.030769 | 0 |
| Sources (in-degree 0) | 8 | 54 |
| Sinks (out-degree 0) | 47 | 65 |
| Reciprocal pairs | 1 | 0 |
| Reciprocity | 0.003165 | 0 |
| In-degree min / median / max | 0 / 2 / 17 | 0 / 1 / 14 |
| In-degree mean | 3.241026 | 1.917949 |
| In-degree quartiles | 1, 2, 4 | 0, 1, 2 |
| In-degree zeros | 8 | 54 |
| Out-degree min / median / max | 0 / 2 / 27 | 0 / 1 / 10 |
| Out-degree mean | 3.241026 | 1.917949 |
| Out-degree quartiles | 1, 2, 5 | 0, 1, 3 |
| Out-degree zeros | 47 | 65 |
| Condensation nodes | 191 | 195 |
| Condensation edges | 615 | 374 |
| Condensation sources / sinks | 8 / 47 | 54 / 65 |
| Condensation longest path (edges) | 18 | 9 |

In-degree histogram (all imports) {degree: modules}: 0: 8, 1: 52, 2: 45, 3: 25, 4: 23, 5: 8, 6: 10, 7: 6, 8: 8, 9: 1, 10: 2, 11: 3, 12: 2, 14: 1, 17: 1

Out-degree histogram (all imports) {degree: modules}: 0: 47, 1: 36, 2: 31, 3: 17, 4: 14, 5: 12, 6: 7, 7: 6, 8: 6, 9: 4, 10: 7, 11: 3, 13: 2, 21: 1, 22: 1, 27: 1

**Top 10 fan-in (all imports)** (ties at cutoff: 1)

| Node | Degree |
|---|---|
| `tropoi.spatial.truncation` | 17 |
| `tropoi.spatial.sigma_coordinate` | 14 |
| `tropoi.physics.constants` | 12 |
| `tropoi.representation.archive.schema` | 12 |
| `tropoi.spatial.laplacian` | 11 |
| `tropoi.spatial.planet` | 11 |
| `tropoi.spatial.states.primitive_equations` | 11 |
| `tropoi.representation.visual.normalization` | 10 |
| `tropoi.spatial.specification` | 10 |
| `tropoi.temporal.integration` | 9 |

**Top 10 fan-out (all imports)** (ties at cutoff: 7)

| Node | Degree |
|---|---|
| `tropoi.cli.main` | 27 |
| `tropoi.run.experiment.models` | 22 |
| `tropoi.run.radiative.model` | 21 |
| `tropoi.representation.visual.viewer_fields` | 13 |
| `tropoi.run.custom.execute` | 13 |
| `tropoi.representation.archive.capsule` | 11 |
| `tropoi.representation.visual.viewer_atmosphere` | 11 |
| `tropoi.spatial.planet` | 11 |
| `tropoi.representation.archive.viewer_manifest` | 10 |
| `tropoi.representation.visual.compose` | 10 |

**Nontrivial strongly connected components (all imports)**

1. (4 modules) `tropoi.physics.radiation.gray`, `tropoi.physics.radiation.kdist`, `tropoi.physics.radiation.native`, `tropoi.physics.radiation.scheme`
2. (2 modules) `tropoi.representation.visual.viewer_atmosphere`, `tropoi.representation.visual.viewer_fields`

**Reciprocal pairs (all imports)**

* `tropoi.representation.visual.viewer_atmosphere` <-> `tropoi.representation.visual.viewer_fields`

## Package-aggregated import graph

Every module is mapped to its containing package (a package's `__init__` to the package itself) and parallel edges merged; edges inside one package are not self-loops but are counted separately: 223 module edges stay inside their package.

| Metric | packages |
|---|---|
| Nodes \|V\| | 31 |
| Directed edges \|E\| | 148 |
| Density | 0.15914 |
| Weakly connected components | 1 |
| WCC sizes | 31 |
| Strongly connected components | 21 |
| Nontrivial SCCs | 5 |
| Nontrivial SCC sizes | 7, 2, 2, 2, 2 |
| Nodes in cycles | 15 |
| Fraction of nodes in cycles | 0.483871 |
| Sources (in-degree 0) | 1 |
| Sinks (out-degree 0) | 4 |
| Reciprocal pairs | 5 |
| Reciprocity | 0.067568 |
| In-degree min / median / max | 0 / 4 / 16 |
| In-degree mean | 4.774194 |
| In-degree quartiles | 2, 4, 6.5 |
| In-degree zeros | 1 |
| Out-degree min / median / max | 0 / 3 / 13 |
| Out-degree mean | 4.774194 |
| Out-degree quartiles | 1, 3, 8 |
| Out-degree zeros | 4 |
| Condensation nodes | 21 |
| Condensation edges | 65 |
| Condensation sources / sinks | 1 / 4 |
| Condensation longest path (edges) | 9 |

**Top 10 fan-in (packages)** (ties at cutoff: 3)

| Node | Degree |
|---|---|
| `tropoi.spatial` | 16 |
| `tropoi.temporal` | 11 |
| `tropoi.temporal.tendencies` | 11 |
| `tropoi.representation.archive` | 9 |
| `tropoi.spatial.grids` | 9 |
| `tropoi.spatial.states` | 9 |
| `tropoi.numerics.native` | 7 |
| `tropoi.run` | 7 |
| `tropoi.physics` | 6 |
| `tropoi.representation.visual` | 6 |

**Top 10 fan-out (packages)** (ties at cutoff: 2)

| Node | Degree |
|---|---|
| `tropoi.cli` | 13 |
| `tropoi.run.experiment` | 13 |
| `tropoi.run.custom` | 12 |
| `tropoi.representation.visual` | 10 |
| `tropoi.run.bve` | 10 |
| `tropoi.run.pe` | 10 |
| `tropoi.run.radiative` | 10 |
| `tropoi.run.swe` | 9 |
| `tropoi.temporal` | 7 |
| `tropoi.representation.archive` | 6 |

**Nontrivial SCCs (packages)**

1. `tropoi.run`, `tropoi.run.airless`, `tropoi.run.bve`, `tropoi.run.experiment`, `tropoi.run.pe`, `tropoi.run.radiative`, `tropoi.run.swe`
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
| `numerics` | `tropoi.numerics` | `tropoi.numerics.native` |

Packages matched by no declared layer: none.

| Metric | layers |
|---|---|
| Nodes \|V\| | 7 |
| Directed edges \|E\| | 17 |
| Density | 0.404762 |
| Weakly connected components | 1 |
| WCC sizes | 7 |
| Strongly connected components | 6 |
| Nontrivial SCCs | 1 |
| Nontrivial SCC sizes | 2 |
| Nodes in cycles | 2 |
| Fraction of nodes in cycles | 0.285714 |
| Sources (in-degree 0) | 1 |
| Sinks (out-degree 0) | 1 |
| Reciprocal pairs | 1 |
| Reciprocity | 0.117647 |
| In-degree min / median / max | 0 / 3 / 4 |
| In-degree mean | 2.428571 |
| In-degree quartiles | 1.5, 3, 3.5 |
| In-degree zeros | 1 |
| Out-degree min / median / max | 0 / 3 / 5 |
| Out-degree mean | 2.428571 |
| Out-degree quartiles | 1.5, 3, 3 |
| Out-degree zeros | 1 |
| Condensation nodes | 6 |
| Condensation edges | 12 |
| Condensation sources / sinks | 1 / 1 |
| Condensation longest path (edges) | 5 |

**Edges against the declared order (layer violations)**

| From | To | Crosses | Module edges | `TYPE_CHECKING` only |
|---|---|---|---|---|
| `tropoi.spatial.initialization` | `tropoi.temporal.tendencies` | spatial -> temporal | 2 | yes |

Module-level import edges involved: 2.

## Class graph

* Classes: 284
* Classes in at least one `inherits` edge (drawn in `class-inheritance.mmd`): 25; with neither an analysed base nor an analysed subclass: 259
* `inherits` edges between analysed classes: 16
* `nests` edges (class defined in a class body): 0
* Bases outside the analysed package: `ArithmeticError` x1, `RuntimeError` x11, `UserWarning` x1, `ValueError` x25, `abc.ABC` x2, `collections.abc.Mapping` x1, `ctypes.Structure` x3, `enum.Enum` x2, `http.server.BaseHTTPRequestHandler` x1, `http.server.ThreadingHTTPServer` x1, `str` x2, `typing.NamedTuple` x2, `typing.Protocol` x3

## Call graph

* Nodes (functions, methods, classes): 2712
* Edges by kind: `call` 2007, `constructor` 91, `instantiate` 671, `override` 6, `self` 534, `super` 4
* Call sites by resolution outcome: builtin 5776, external 3763, internal 4403, unresolved 6311

| Scoped graph | Roots | Depth | Nodes | Edges | Truncated nodes | Reachable (unbounded) |
|---|---|---|---|---|---|---|
| `calls/airless-mercury.mmd` | `tropoi.run.airless.config.mercury_vpw99`, `tropoi.run.airless.config.mercury_hayne_analogue`, `tropoi.run.airless.experiment.load_tier2` | 4 | 12 | 11 | 0 | 12 |
| `calls/cli-capsule-command.mmd` | `tropoi.cli.capsule._command` | 4 | 14 | 21 | 0 | 14 |
| `calls/cli-gen.mmd` | `tropoi.cli.main._cmd_gen` | 4 | 28 | 29 | 7 | 56 |
| `calls/cli-inspect.mmd` | `tropoi.cli.main._cmd_inspect` | 4 | 67 | 92 | 8 | 106 |
| `calls/cli-list-experiments.mmd` | `tropoi.cli.main._cmd_list_experiments` | 4 | 20 | 34 | 3 | 23 |
| `calls/cli-list-models.mmd` | `tropoi.cli.main._cmd_list_models` | 4 | 2 | 1 | 0 | 2 |
| `calls/cli-list-scenarios.mmd` | `tropoi.cli.main._cmd_list_scenarios` | 4 | 1 | 0 | 0 | 1 |
| `calls/cli-plot.mmd` | `tropoi.cli.main._cmd_plot` | 4 | 50 | 59 | 3 | 88 |
| `calls/cli-recompile.mmd` | `tropoi.cli.main._cmd_recompile` | 4 | 6 | 5 | 0 | 6 |
| `calls/cli-run-airless.mmd` | `tropoi.cli.main._cmd_run_airless` | 4 | 21 | 24 | 4 | 42 |
| `calls/cli-run-bve.mmd` | `tropoi.cli.main._cmd_run_bve` | 4 | 45 | 60 | 13 | 221 |
| `calls/cli-run-pe.mmd` | `tropoi.cli.main._cmd_run_pe` | 4 | 57 | 66 | 19 | 183 |
| `calls/cli-run-swe.mmd` | `tropoi.cli.main._cmd_run_swe` | 4 | 83 | 120 | 15 | 223 |
| `calls/cli-terrain-run-prepare.mmd` | `tropoi.cli.terrain.run_prepare` | 4 | 46 | 63 | 4 | 101 |
| `calls/cli-view.mmd` | `tropoi.cli.main._cmd_view` | 4 | 10 | 9 | 3 | 96 |
| `calls/cli-viewer.mmd` | `tropoi.cli.main._cmd_viewer` | 4 | 62 | 76 | 12 | 142 |
| `calls/custom-initial-states.mmd` | `tropoi.run.custom.execute.run_initial_state`, `tropoi.run.custom.presets.initial_state_from_preset`, `tropoi.run.custom.prepare.prepare_bve_state`, `tropoi.run.custom.prepare.prepare_swe_state` | 4 | 154 | 246 | 13 | 278 |
| `calls/experiment-from-python.mmd` | `tropoi.run.experiment.configure` | 4 | 20 | 34 | 1 | 22 |
| `calls/sky-hypothetical.mmd` | `tropoi.representation.visual.sky.write_sky_page`, `tropoi.representation.visual.sky.standalone_page` | 4 | 16 | 18 | 1 | 17 |
| `calls/sky-numpy-reference.mmd` | `tropoi.representation.visual.sky.radiance_table`, `tropoi.representation.visual.sky.star_path_column`, `tropoi.representation.visual.sky.optical_depth_diagnostic`, `tropoi.physics.column.thin_atmosphere_mass_kg`, `tropoi.physics.column.thin_atmosphere_surface_pressure_pa`, `tropoi.physics.rayleigh.composition_cross_section` | 4 | 11 | 8 | 0 | 11 |
| `calls/sky-saved-column.mmd` | `tropoi.temporal.simulation.Simulation.sky`, `tropoi.representation.archive.capsule.CapsuleStorage.sky`, `tropoi.representation.archive.held_suarez.HeldSuarezStorage.sky` | 4 | 34 | 38 | 2 | 36 |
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
