"""Marginal ancestral codon-state reconstruction on a fixed tree.

The output contains full posterior distributions, not only the maximum a
posteriori (MAP) state.  The MAP state is a point summary and must not be
reported as an observed historical codon.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .likelihood import coerce_alignment
from .model_base import CodonModel
from .tree import TreeNode, ensure_tree


@dataclass
class NodePosterior:
    name: str
    probabilities: np.ndarray  # n_sites x n_states
    map_states: np.ndarray
    map_codons: list[str]
    confidence: np.ndarray
    entropy: np.ndarray

    @property
    def mean_confidence(self) -> float:
        return float(np.mean(self.confidence)) if self.confidence.size else 0.0

    @property
    def sequence(self) -> str:
        return "".join(self.map_codons)


@dataclass
class AncestralReconstruction:
    tree: TreeNode
    model_name: str
    nodes: dict[str, NodePosterior]
    site_table: list[dict[str, Any]]
    n_sites: int
    mean_confidence: float
    warnings: list[str] = field(default_factory=list)

    @property
    def internal_sequences(self) -> dict[str, str]:
        return {name: node.sequence for name, node in self.nodes.items()}

    @property
    def root(self) -> NodePosterior | None:
        return self.nodes.get(self.tree.name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "n_sites": self.n_sites,
            "mean_confidence": self.mean_confidence,
            "tree_newick": self.tree.to_newick(),
            "internal_sequences": self.internal_sequences,
            "site_table": self.site_table,
            "warnings": self.warnings,
            "caveat": "祖先状态为后验概率重建；MAP 状态不是已观察到的真实历史。",
        }


def _normalise(v: np.ndarray) -> np.ndarray:
    total = float(v.sum())
    if total <= 0 or not np.isfinite(total):
        return np.full(v.shape, 1.0 / v.size)
    return v / total


def reconstruct_ancestral_states(
    tree: TreeNode | str,
    model: CodonModel,
    sequences: Any,
    *,
    include_leaves: bool = False,
) -> AncestralReconstruction:
    tree = ensure_tree(tree)
    alignment = coerce_alignment(sequences, model, tree)
    states = alignment.states
    n_sites = states.shape[1]
    leaves = tree.leaves()
    leaf_index = {leaf.name: i for i, leaf in enumerate(leaves)}
    pi = model.stationary_frequencies
    p_matrices = {
        node.name: model.calculate_transition_matrix(float(node.length))
        for node in tree.preorder() if node is not tree
    }

    internal_nodes = tree.internal_nodes()
    if not include_leaves:
        target_nodes = internal_nodes
    else:
        target_nodes = tree.nodes()
    posteriors: dict[str, np.ndarray] = {
        node.name: np.zeros((n_sites, model.n_states), dtype=float) for node in target_nodes
    }

    for site in range(n_sites):
        upward: dict[str, np.ndarray] = {}
        for node in tree.postorder():
            if node.is_leaf:
                vec = np.ones(model.n_states, dtype=float)
                obs = int(states[leaf_index[node.name], site])
                if obs >= 0:
                    vec[:] = 0.0
                    vec[obs] = 1.0
                upward[node.name] = vec
            else:
                prod = np.ones(model.n_states, dtype=float)
                for child in node.children:
                    contrib = p_matrices[child.name] @ upward[child.name]
                    prod *= contrib
                upward[node.name] = _normalise(prod)

        downward: dict[str, np.ndarray] = {tree.name: _normalise(pi.copy())}
        for parent in tree.preorder():
            for child in parent.children:
                sibling_factor = np.ones(model.n_states, dtype=float)
                for sibling in parent.children:
                    if sibling is not child:
                        sibling_factor *= upward[sibling.name]
                down = (downward[parent.name] @ p_matrices[child.name]) * sibling_factor
                downward[child.name] = _normalise(down)

        for node in target_nodes:
            posterior = _normalise(downward[node.name] * upward[node.name])
            posteriors[node.name][site] = posterior

    nodes: dict[str, NodePosterior] = {}
    table: list[dict[str, Any]] = []
    all_confidences = []
    for node in target_nodes:
        probs = posteriors[node.name]
        map_states = np.argmax(probs, axis=1)
        map_codons = [model.space.codon(int(i)) for i in map_states]
        confidence = probs[np.arange(n_sites), map_states]
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-300, None)), axis=1)
        nodes[node.name] = NodePosterior(
            name=node.name,
            probabilities=probs,
            map_states=map_states,
            map_codons=map_codons,
            confidence=confidence,
            entropy=entropy,
        )
        all_confidences.extend(confidence.tolist())
        for site in range(n_sites):
            order = np.argsort(probs[site])[::-1]
            alternatives = [
                {
                    "codon": model.space.codon(int(k)),
                    "probability": float(probs[site, k]),
                }
                for k in order[:3]
            ]
            table.append({
                "node": node.name,
                "site": site + 1,
                "map_codon": map_codons[site],
                "posterior_probability": float(confidence[site]),
                "entropy": float(entropy[site]),
                "alternatives": alternatives,
            })

    warnings = []
    if all_confidences:
        low_fraction = float(np.mean(np.asarray(all_confidences) < 0.8))
        if low_fraction > 0.3:
            warnings.append(
                f"{low_fraction:.0%} 的祖先密码子后验概率低于 0.8，"
                "祖先序列重建不确定性较高；请查看完整后验分布而非仅 MAP 状态。"
            )
    return AncestralReconstruction(
        tree=tree,
        model_name=model.name,
        nodes=nodes,
        site_table=table,
        n_sites=n_sites,
        mean_confidence=float(np.mean(all_confidences)) if all_confidences else 0.0,
        warnings=warnings,
    )
