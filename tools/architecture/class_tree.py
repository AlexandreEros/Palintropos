"""Physical source containment and its two exhaustive views."""
from __future__ import annotations

import ast
import html
import json
from base64 import b32encode
from dataclasses import asdict, dataclass
from hashlib import blake2b
from pathlib import Path, PurePosixPath

from .mermaid import HEADER, label
from .sources import Project

# Mermaid's defaults. Hosts such as GitHub cannot raise them, so the tree must fit.
MERMAID_MAX_TEXT_SIZE = 50_000
MERMAID_MAX_EDGES = 500


@dataclass(frozen=True)
class Node:
    id: str
    name: str
    kind: str
    parent: str | None
    path: str
    source: str
    line: int | None = None


class _ClassDefinitions(ast.NodeVisitor):
    """Index each definition site, with Python lexical names and tree parents."""

    def __init__(self, module: str, source: str, nodes: list[Node]):
        self.scope = module
        self.source = source
        self.nodes = nodes
        self.parent = f"m:{source}"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        identity = f"c:{self.source}:{node.lineno}"
        path = f"{self.scope}.{node.name}"
        self.nodes.append(Node(identity, node.name, "class", self.parent, path,
                               self.source, node.lineno))
        previous = self.scope, self.parent
        self.scope, self.parent = path, identity
        self.generic_visit(node)
        self.scope, self.parent = previous

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        previous = self.scope
        self.scope = f"{previous}.{node.name}.<locals>"
        self.generic_visit(node)
        self.scope = previous

    visit_AsyncFunctionDef = visit_FunctionDef


def build_tree(project: Project) -> list[Node]:
    root = PurePosixPath(project.package)
    directories = {root}
    nodes: list[Node] = []
    for source, module in sorted(project.files.items()):
        file = PurePosixPath(source)
        directories.update(parent for parent in file.parents if parent.is_relative_to(root))
        qualified = f"{module.name}.__init__" if module.is_package else module.name
        nodes.append(Node(f"m:{source}", file.name, "module", f"d:{file.parent}", qualified,
                          source))
        _ClassDefinitions(module.name, source, nodes).visit(module.tree)

    folders = [
        Node(f"d:{directory}", directory.name, "package",
             None if directory == root else f"d:{directory.parent}",
             ".".join(directory.parts), directory.as_posix())
        for directory in sorted(directories)
    ]
    return _with_classes(folders + nodes)


def _with_classes(tree: list[Node]) -> list[Node]:
    """The classes and the directories and files above them, plus the root."""
    by_id = {node.id: node for node in tree}
    keep = {node.id for node in tree if node.parent is None}
    for node in tree:
        if node.kind == "class":
            while node is not None and node.id not in keep:
                keep.add(node.id)
                node = by_id.get(node.parent)
    return [node for node in tree if node.id in keep]


def without_private(nodes: list[Node]) -> list[Node]:
    """The tree that is drawn: the atlas has every class, but the drawing must stay within Mermaid's limits,
    so a class whose name starts with an underscore, and what it contains, is left out."""
    by_id = {node.id: node for node in nodes}

    def private(node):
        return node is not None and node.kind == "class" and (
            node.name.startswith("_") or private(by_id.get(node.parent)))
    public = [node for node in nodes if not private(node)]
    # Of the files and directories, only those that this empties go: any other is for the check to find.
    emptied = {node.id for node in _with_classes(nodes)} - {node.id for node in _with_classes(public)}
    return [node for node in public if node.id not in emptied]


def mermaid_id(identity: str) -> str:
    # Short, stable IDs keep the complete chart within Mermaid's text limit.
    return "n" + b32encode(blake2b(identity.encode(), digest_size=8).digest()).decode().rstrip("=")


def mermaid_label(node: Node) -> str:
    # The edges already give the location; the atlas shows the qualified path and line.
    return label(node.name)


def render_mermaid(nodes: list[Node]) -> str:
    lines = [HEADER, "%% Source containment. Open class-atlas.html to explore subtrees.",
             "%% Only public classes and the directories and files that contain them are drawn.",
             "flowchart LR",
             "    classDef packageNode fill:#eee9fc,color:#423781,stroke:#b9abe5",
             "    classDef moduleNode fill:#e5f2ff,color:#28567c,stroke:#a5c9e8",
             "    classDef classNode fill:#e3f5ea,color:#1f6441,stroke:#a3d3b5"]
    for node in nodes:
        lines.append(f"    {mermaid_id(node.id)}[{mermaid_label(node)}]:::{node.kind}Node")
    for node in nodes:
        if node.parent:
            lines.append(f"    {mermaid_id(node.parent)} --> {mermaid_id(node.id)}")
    return "\n".join(lines) + "\n"


def render_html(nodes: list[Node], title: str) -> str:
    template = Path(__file__).with_name("class_atlas.html").read_text(encoding="utf-8")
    data = json.dumps([asdict(node) for node in nodes], ensure_ascii=False, indent=None)
    # Escape the HTML parser's script delimiters, including in paths from the filesystem.
    return (template.replace("__TITLE__", html.escape(title))
            .replace("__TREE_DATA__", data.replace("<", r"\u003c"), 1))
