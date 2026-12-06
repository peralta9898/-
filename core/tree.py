"""Small, serialisable phylogenetic tree used by simulation and inference."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from io import StringIO
from math import isfinite
from pathlib import Path
from typing import Iterable, Iterator

try:  # Biopython is a declared dependency but a clear error is preferable.
    from Bio import Phylo
except ImportError:  # pragma: no cover - exercised only in minimal environments
    Phylo = None  # type: ignore[assignment]


@dataclass
class TreeNode:
    name: str = ""
    length: float = 0.0
    children: list["TreeNode"] = field(default_factory=list)
    support: float | None = None

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def leaves(self) -> list["TreeNode"]:
        if self.is_leaf:
            return [self]
        out: list[TreeNode] = []
        for child in self.children:
            out.extend(child.leaves())
        return out

    def leaf_names(self) -> list[str]:
        return [leaf.name for leaf in self.leaves()]

    def nodes(self) -> list["TreeNode"]:
        return list(self.preorder())

    def preorder(self) -> Iterator["TreeNode"]:
        yield self
        for child in self.children:
            yield from child.preorder()

    def postorder(self) -> Iterator["TreeNode"]:
        for child in self.children:
            yield from child.postorder()
        yield self

    def internal_nodes(self) -> list["TreeNode"]:
        return [node for node in self.preorder() if not node.is_leaf]

    def find(self, name: str) -> "TreeNode":
        for node in self.preorder():
            if node.name == name:
                return node
        raise KeyError(f"树中不存在节点 {name!r}。")

    def copy(self) -> "TreeNode":
        return TreeNode(
            name=self.name,
            length=self.length,
            children=[child.copy() for child in self.children],
            support=self.support,
        )

    def path_length_to_leaves(self) -> dict[str, float]:
        out: dict[str, float] = {}

        def walk(node: TreeNode, current: float) -> None:
            if node.is_leaf:
                out[node.name] = current
            for child in node.children:
                walk(child, current + float(child.length))

        walk(self, 0.0)
        return out

    def depth(self) -> int:
        if self.is_leaf:
            return 0
        return 1 + max(child.depth() for child in self.children)

    def to_newick(self, include_support: bool = True) -> str:
        def label(node: TreeNode) -> str:
            if node.is_leaf:
                return _quote_newick(node.name)
            if include_support and node.support is not None:
                return f"{node.support:.6f}"
            if node.name and not node.name.startswith("Node"):
                return _quote_newick(node.name)
            return ""

        def rec(node: TreeNode) -> str:
            if node.is_leaf:
                text = label(node)
            else:
                text = "(" + ",".join(rec(c) for c in node.children) + ")" + label(node)
            if node is not self and node.length is not None:
                text += f":{float(node.length):.10g}"
            return text

        return rec(self) + ";"

    def validate(self, require_branch_lengths: bool = True) -> None:
        if not self.children:
            raise ValueError("系统发生树必须至少有一个叶节点。")
        leaves = self.leaves()
        names = [leaf.name for leaf in leaves]
        if any(not name for name in names):
            raise ValueError("所有叶节点必须有名称。")
        if len(set(names)) != len(names):
            raise ValueError("叶节点名称必须唯一。")
        if require_branch_lengths:
            for node in self.preorder():
                if node is self:
                    continue
                if node.length is None or not isfinite(float(node.length)) or float(node.length) < 0:
                    raise ValueError(f"分支 {node.name!r} 的长度必须为非负有限数。")
        all_names = [n.name for n in self.preorder() if n.name]
        if len(set(all_names)) != len(all_names):
            raise ValueError("节点名称必须唯一（包括内部节点）。")


def _quote_newick(name: str) -> str:
    if any(ch in name for ch in "():,; \t\n"):
        return "'" + name.replace("'", "''") + "'"
    return name


def from_biopython(clade) -> TreeNode:
    name = clade.name or ""
    support = getattr(clade, "confidence", None)
    if clade.clades and name:
        # Many Newick writers put bootstrap support in the internal label.
        try:
            numeric = float(name)
        except ValueError:
            numeric = None
        if numeric is not None and support is None:
            support = numeric
            name = ""
    node = TreeNode(
        name=name,
        length=float(clade.branch_length) if clade.branch_length is not None else 0.0,
        support=support,
    )
    node.children = [from_biopython(child) for child in clade.clades]
    return node


def _assign_unique_names(root: TreeNode) -> None:
    used: set[str] = set()
    counter = 1
    for node in root.preorder():
        original = node.name
        if node.is_leaf:
            if not original:
                node.name = f"Taxon{counter}"
            counter += 1
        else:
            if not original or original in used:
                node.name = f"Node{counter}"
                counter += 1
        if node.name in used:
            suffix = 2
            base = node.name
            while f"{base}_{suffix}" in used:
                suffix += 1
            node.name = f"{base}_{suffix}"
        used.add(node.name)
    if not root.name:
        root.name = "Root"


def from_newick(newick: str, require_branch_lengths: bool = True) -> TreeNode:
    """Parse a Newick string into a validated :class:`TreeNode`."""
    if Phylo is None:
        raise ImportError("解析 Newick 需要 Biopython。请先安装 biopython。")
    text = str(newick).strip()
    if not text:
        raise ValueError("Newick 字符串为空。")
    try:
        biotree = Phylo.read(StringIO(text), "newick")
    except Exception as exc:
        raise ValueError(f"无法解析 Newick: {exc}") from exc
    root = from_biopython(biotree.root)
    root.length = 0.0
    _assign_unique_names(root)
    root.validate(require_branch_lengths=require_branch_lengths)
    return root


def read_newick(path: str | Path, require_branch_lengths: bool = True) -> TreeNode:
    return from_newick(Path(path).read_text(encoding="utf-8"), require_branch_lengths)


def write_newick(tree: TreeNode, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tree.to_newick(), encoding="utf-8")
    return path


def to_biopython(root: TreeNode):
    if Phylo is None:
        raise ImportError("写出 Biopython 树需要 Biopython。")
    clade = Phylo.BaseTree.Clade(
        name=root.name if not root.is_leaf else root.name,
        branch_length=root.length,
        confidence=root.support,
    )
    clade.clades = [to_biopython(child) for child in root.children]
    return clade


def distance_matrix_from_tree(root: TreeNode) -> tuple[list[str], list[list[float]]]:
    """Patristic distances among leaves."""
    leaves = root.leaves()
    names = [leaf.name for leaf in leaves]
    paths: dict[str, list[tuple[str, float]]] = {}

    def walk(node: TreeNode, ancestors: list[tuple[str, float]], current: float) -> None:
        path = ancestors + [(node.name, current)]
        if node.is_leaf:
            paths[node.name] = path
        for child in node.children:
            walk(child, path, current + float(child.length))

    walk(root, [], 0.0)
    matrix = []
    for a in names:
        row = []
        for b in names:
            pa, pb = paths[a], paths[b]
            common = 0
            for (na, da), (nb, db) in zip(pa, pb):
                if na == nb:
                    common += 1
                else:
                    break
            row.append(pa[-1][1] + pb[-1][1] - 2 * pa[common - 1][1])
        matrix.append(row)
    return names, matrix


def tree_summary(root: TreeNode) -> dict[str, object]:
    lengths = [float(n.length) for n in root.preorder() if n is not root]
    leaves = root.leaves()
    return {
        "n_leaves": len(leaves),
        "n_internal": len(root.internal_nodes()),
        "n_branches": len(lengths),
        "total_branch_length": float(sum(lengths)),
        "min_branch_length": float(min(lengths)) if lengths else 0.0,
        "max_branch_length": float(max(lengths)) if lengths else 0.0,
        "leaf_names": [leaf.name for leaf in leaves],
        "is_bifurcating": all(len(n.children) == 2 for n in root.internal_nodes()),
    }


def ensure_tree(tree: TreeNode | str) -> TreeNode:
    if isinstance(tree, TreeNode):
        tree.validate(require_branch_lengths=True)
        return tree
    return from_newick(tree)
