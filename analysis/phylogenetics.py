"""Tree inference: IQ-TREE 2 integration and an internal NJ fallback."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import expm

from core.tree import (
    TreeNode,
    from_newick,
    tree_summary,
    write_newick,
)
from .sequence_analysis import CodonAlignment

try:
    from Bio import Phylo
    from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
except ImportError:  # pragma: no cover
    Phylo = None  # type: ignore[assignment]
    DistanceMatrix = None  # type: ignore[assignment]
    DistanceTreeConstructor = None  # type: ignore[assignment]


@dataclass
class TreeInferenceResult:
    method: str
    tree: TreeNode | None
    success: bool
    message: str
    command: list[str] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    log_path: str | None = None
    treefile_path: str | None = None
    notes: list[str] = field(default_factory=list)
    support: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "success": bool(self.success),
            "message": self.message,
            "command": list(self.command),
            "stdout_tail": self.stdout[-5000:],
            "stderr_tail": self.stderr[-5000:],
            "log_path": self.log_path,
            "treefile_path": self.treefile_path,
            "notes": list(self.notes),
            "support": dict(self.support),
            "tree_newick": self.tree.to_newick() if self.tree is not None else None,
        }


def iqtree_executable() -> str | None:
    env = os.environ.get("IQTREE_BIN")
    if env and Path(env).exists():
        return env
    for name in ("iqtree2", "iqtree", "iqtree2.exe", "iqtree.exe"):
        found = shutil.which(name)
        if found:
            return found
    return None


def iqtree_available() -> bool:
    return iqtree_executable() is not None


def iqtree_install_instructions() -> str:
    return (
        "未检测到 IQ-TREE 2。请从 http://www.iqtree.org/ 下载对应平台版本，"
        "将 iqtree2（Windows 为 iqtree2.exe）加入 PATH，或设置环境变量 IQTREE_BIN 指向可执行文件。"
        "未安装时 CES Pro 仍可使用内置邻接法 (NJ) 构建树，但该树不等同于最大似然树。"
    )


def run_iqtree(
    alignment: CodonAlignment,
    *,
    workdir: str | Path = "results/iqtree",
    prefix: str = "ces_iqtree",
    model: str = "GY",
    frequency: str = "F3X4",
    bootstrap: int = 1000,
    threads: int = 1,
    iqtree_path: str | None = None,
    timeout: int = 3600,
    require_available: bool = False,
) -> TreeInferenceResult:
    """Run IQ-TREE 2 on a codon alignment and preserve the full log/command.

    IQ-TREE does not implement CES-MNV.  For that model use a classical GY or
    MG proxy and label the proxy explicitly.
    """
    executable = iqtree_path or iqtree_executable()
    if executable is None:
        message = iqtree_install_instructions()
        if require_available:
            raise FileNotFoundError(message)
        return TreeInferenceResult("iqtree2", None, False, message)

    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    alignment_path = (workdir / f"{prefix}.phy").resolve()
    alignment.write_phylip(alignment_path, relaxed=True)
    prefix_path = (workdir / prefix).resolve()
    model_string = str(model)
    if frequency:
        model_string += f"+{frequency}"
    bootstrap = int(bootstrap)
    bootstrap_flag = None
    if bootstrap <= 0:
        bootstrap_flag = None
    elif bootstrap >= 1000:
        bootstrap_flag = "-B"  # ultrafast bootstrap requires >=1000 replicates
    else:
        bootstrap_flag = "-b"  # standard bootstrap supports smaller replicate counts
    cmd = [
        executable,
        "-s", str(alignment_path),
        "-st", "CODON",
        "-m", model_string,
        "-T", str(int(threads)),
        "--prefix", str(prefix_path),
        "--quiet",
    ]
    if bootstrap_flag:
        cmd.extend([bootstrap_flag, str(bootstrap)])
    (workdir / f"{prefix}.command.txt").write_text(" ".join(cmd), encoding="utf-8")
    try:
        proc = subprocess.run(
            cmd,
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return TreeInferenceResult(
            "iqtree2", None, False, f"IQ-TREE 超时（>{timeout}s）。",
            command=cmd, stdout=exc.stdout or "", stderr=exc.stderr or "",
            log_path=str(workdir / f"{prefix}.log"),
        )
    treefile = workdir / f"{prefix}.treefile"
    contree = workdir / f"{prefix}.contree"
    tree_path = treefile if treefile.exists() else (contree if contree.exists() else None)
    tree = None
    notes = []
    if bootstrap_flag == "-b":
        notes.append("IQ-TREE bootstrap < 1000，使用标准 bootstrap (-b)；>=1000 时使用 UFBoot (-B)。")
    if tree_path:
        try:
            tree = from_newick(tree_path.read_text(encoding="utf-8").strip())
            notes.append(f"读取 IQ-TREE 树文件: {tree_path.name}")
        except Exception as exc:
            notes.append(f"IQ-TREE 树文件解析失败: {exc}")
    log_path = workdir / f"{prefix}.log"
    if not log_path.exists():
        log_path = None
    success = proc.returncode == 0 and tree is not None
    message = "IQ-TREE 2 运行成功。" if success else (
        f"IQ-TREE 退出码 {proc.returncode}，请检查日志与安装。"
    )
    return TreeInferenceResult(
        method="iqtree2",
        tree=tree,
        success=success,
        message=message,
        command=cmd,
        stdout=proc.stdout,
        stderr=proc.stderr,
        log_path=str(log_path) if log_path else None,
        treefile_path=str(tree_path) if tree_path else None,
        notes=notes,
    )


def parse_iqtree_log(path: str | Path) -> dict[str, str]:
    """Extract selected model/statistics lines while preserving the raw log."""
    path = Path(path)
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        for key in ("Best-fit model", "Log-likelihood", "AIC", "BIC", "Tree log-likelihood"):
            if stripped.startswith(key):
                # Keep the last value: IQ-TREE logs preliminary NJ/starting
                # likelihoods before the final optimized tree likelihood.
                out[key] = stripped
    return out


def _distance_matrix(
    alignment: CodonAlignment,
    model: str = "JC69",
) -> tuple[list[str], np.ndarray]:
    names = alignment.names
    n = len(names)
    matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = alignment.state_matrix[i], alignment.state_matrix[j]
            valid = (a >= 0) & (b >= 0)
            if not np.any(valid):
                d = 1.0
            else:
                p = float(np.mean(a[valid] != b[valid]))
                if model.upper() in ("JC69", "JC", "JUKES-CANTOR"):
                    d = 10.0 if p >= 0.749999 else -0.75 * np.log(max(1e-12, 1.0 - 4.0 * p / 3.0))
                elif model.upper() in ("IDENTITY", "P", "P-DISTANCE"):
                    d = p
                else:
                    raise ValueError("NJ 距离模型仅支持 JC69 或 identity。")
            matrix[i, j] = matrix[j, i] = float(d)
    return names, matrix


def neighbor_joining_tree(
    alignment: CodonAlignment,
    distance_model: str = "JC69",
) -> TreeNode:
    if DistanceMatrix is None or DistanceTreeConstructor is None or Phylo is None:
        raise ImportError("NJ 树构建需要 Biopython。")
    names, matrix = _distance_matrix(alignment, distance_model)
    lower = []
    for i in range(len(names)):
        row = [0.0] * (i + 1)
        for j in range(i):
            row[j] = float(matrix[i, j])
        lower.append(row)
    dm = DistanceMatrix(names, lower)
    biotree = DistanceTreeConstructor().nj(dm)
    # Neighbor-joining can produce small negative branches on non-additive
    # distance matrices.  Truncate them to zero rather than silently passing
    # an invalid negative branch into likelihood/ancestral calculations.
    for clade in biotree.find_clades():
        if clade.branch_length is not None and clade.branch_length < 0:
            clade.branch_length = 0.0
    text = StringIO()
    Phylo.write(biotree, text, "newick")
    tree = from_newick(text.getvalue())
    tree.length = 0.0
    return tree


def _clade_sets(tree: TreeNode) -> set[frozenset[str]]:
    out = set()
    for node in tree.internal_nodes():
        if node is tree:
            continue
        leaves = frozenset(leaf.name for leaf in node.leaves())
        if 1 < len(leaves) < len(tree.leaves()):
            out.add(leaves)
    return out


def nj_tree_with_bootstrap(
    alignment: CodonAlignment,
    *,
    n_bootstrap: int = 100,
    distance_model: str = "JC69",
    seed: int = 2026,
) -> tuple[TreeNode, dict[str, float], TreeInferenceResult]:
    """NJ tree with rooted-clade bootstrap percentages."""
    tree = neighbor_joining_tree(alignment, distance_model)
    support: dict[str, float] = {}
    notes = ["内置 NJ 树使用密码子位点重采样 bootstrap；不是最大似然分析。"]
    if n_bootstrap > 0 and Phylo is not None:
        rng = np.random.default_rng(seed)
        counts: dict[frozenset[str], int] = {}
        for _ in range(int(n_bootstrap)):
            positions = rng.integers(0, alignment.n_sites, size=alignment.n_sites)
            replicate = alignment.subset_sites(positions.tolist())
            try:
                rep_tree = neighbor_joining_tree(replicate, distance_model)
                for clade in _clade_sets(rep_tree):
                    counts[clade] = counts.get(clade, 0) + 1
            except Exception:
                continue
        for node in tree.internal_nodes():
            leaves = frozenset(leaf.name for leaf in node.leaves())
            if node is tree or len(leaves) <= 1 or len(leaves) >= len(tree.leaves()):
                continue
            value = 100.0 * counts.get(leaves, 0) / max(1, n_bootstrap)
            node.support = value
            support[node.name] = value
    if n_bootstrap <= 0:
        notes.append("bootstrap 未启用。")
    result = TreeInferenceResult(
        method=f"NJ ({distance_model})",
        tree=tree,
        success=True,
        message="内置邻接法完成；bootstrap 支持率按密码子位点重采样。",
        notes=notes,
        support=support,
    )
    return tree, support, result


def infer_tree(
    alignment: CodonAlignment,
    method: str = "auto",
    *,
    workdir: str | Path = "results/tree",
    model: str = "GY",
    frequency: str = "F3X4",
    bootstrap: int = 100,
    seed: int = 2026,
    iqtree_path: str | None = None,
    timeout: int = 3600,
) -> TreeInferenceResult:
    """Infer a tree with IQ-TREE when available/requested, else NJ."""
    method = method.lower()
    if method in ("auto", "iqtree", "iqtree2"):
        executable = iqtree_path or iqtree_executable()
        if executable is not None:
            result = run_iqtree(
                alignment, workdir=workdir, model=model, frequency=frequency,
                bootstrap=bootstrap, iqtree_path=executable, timeout=timeout,
            )
            if result.success:
                if result.tree is not None:
                    for node in result.tree.internal_nodes():
                        if node.support is not None:
                            result.support[node.name] = float(node.support)
                return result
            result.notes.append("IQ-TREE 失败，已回退到内置 NJ。")
        elif method != "auto":
            result = TreeInferenceResult(
                "iqtree2", None, False, iqtree_install_instructions(),
                notes=["未安装 IQ-TREE，已使用 NJ 回退。"],
            )
            tree, support, nj_result = nj_tree_with_bootstrap(
                alignment, n_bootstrap=bootstrap, seed=seed,
            )
            nj_result.notes.extend(result.notes)
            return nj_result
    tree, support, result = nj_tree_with_bootstrap(
        alignment, n_bootstrap=bootstrap, seed=seed,
    )
    return result


def robinson_foulds(tree_a: TreeNode, tree_b: TreeNode) -> dict[str, Any]:
    """Robinson-Foulds distance on unrooted non-trivial bipartitions."""
    leaves_a = set(tree_a.leaf_names())
    leaves_b = set(tree_b.leaf_names())
    if leaves_a != leaves_b:
        raise ValueError("比较树形时叶节点集合必须一致。")

    def splits(tree: TreeNode) -> set[frozenset[str]]:
        out = set()
        all_leaves = frozenset(tree.leaf_names())
        for clade in _clade_sets(tree):
            other = all_leaves - clade
            out.add(clade if len(clade) <= len(other) else other)
        return out

    a, b = splits(tree_a), splits(tree_b)
    rf = len(a ^ b)
    max_rf = len(a) + len(b)
    return {
        "rf_distance": int(rf),
        "max_rf": int(max_rf),
        "normalized_rf": float(rf / max_rf) if max_rf else 0.0,
        "shared_splits": len(a & b),
        "tree_a_newick": tree_a.to_newick(),
        "tree_b_newick": tree_b.to_newick(),
    }


def tree_report(tree: TreeNode) -> dict[str, Any]:
    return {
        **tree_summary(tree),
        "newick": tree.to_newick(),
    }
