"""Felsenstein pruning likelihood for codon models on a fixed tree.

The likelihood is conditional on the supplied topology and branch lengths.
Branch lengths are expressed in the time unit of the model after
normalisation.  Site patterns are compressed for efficiency; scaling at each
internal node prevents numerical underflow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .codon_space import CodonSpace
from .genetic_code import get_genetic_code, normalize_codon
from .model_base import CodonModel
from .tree import TreeNode, ensure_tree


@dataclass
class AlignmentData:
    names: list[str]
    states: np.ndarray  # n_taxa x n_sites, -1 missing
    n_sites: int
    source: str = ""

    @property
    def n_taxa(self) -> int:
        return len(self.names)


@dataclass
class LikelihoodResult:
    log_likelihood: float
    n_sites: int
    n_patterns: int
    n_taxa: int
    site_log_likelihoods: np.ndarray
    pattern_log_likelihoods: np.ndarray
    pattern_counts: np.ndarray
    tree_newick: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_likelihood": float(self.log_likelihood),
            "n_sites": int(self.n_sites),
            "n_patterns": int(self.n_patterns),
            "n_taxa": int(self.n_taxa),
            "tree_newick": self.tree_newick,
        }


def coerce_alignment(
    sequences: Any,
    model: CodonModel,
    tree: TreeNode | None = None,
) -> AlignmentData:
    """Accept CodonAlignment, mapping name->codon/nucleotide sequence, or array."""
    from analysis.sequence_analysis import CodonAlignment

    if isinstance(sequences, CodonAlignment):
        data = AlignmentData(
            names=list(sequences.names),
            states=sequences.state_matrix.copy(),
            n_sites=sequences.n_sites,
            source=sequences.source,
        )
    elif isinstance(sequences, AlignmentData):
        data = AlignmentData(
            names=list(sequences.names),
            states=sequences.states.copy(),
            n_sites=sequences.n_sites,
            source=sequences.source,
        )
    elif isinstance(sequences, Mapping):
        names = list(sequences.keys())
        parsed: list[list[int]] = []
        lengths = set()
        for name in names:
            value = sequences[name]
            if isinstance(value, np.ndarray):
                codes = [int(v) for v in np.ravel(value)]
            else:
                text = "".join(str(value).split()).upper().replace("U", "T")
                if len(text) % 3 != 0:
                    raise ValueError(f"序列 {name} 长度不是 3 的倍数。")
                codes = []
                for pos in range(0, len(text), 3):
                    codon = normalize_codon(text[pos:pos + 3])
                    if codon in ("---", "NNN") or set(codon) <= {"-", "N"}:
                        codes.append(-1)
                    elif codon in model.space.code.forward_table:
                        codes.append(model.space.index(codon))
                    else:
                        raise ValueError(f"序列 {name} 包含不在有义状态空间中的密码子 {codon}。")
            lengths.add(len(codes))
            parsed.append(codes)
        if len(lengths) != 1:
            raise ValueError("所有序列必须具有相同的密码子位点数。")
        states = np.asarray(parsed, dtype=int).reshape(len(names), lengths.pop())
        data = AlignmentData(names=names, states=states, n_sites=states.shape[1], source="mapping")
    else:
        raise TypeError("sequences 应为 CodonAlignment、AlignmentData 或 name->sequence 映射。")

    if tree is not None:
        leaf_names = [leaf.name for leaf in tree.leaves()]
        if set(leaf_names) != set(data.names):
            missing = sorted(set(leaf_names) - set(data.names))
            extra = sorted(set(data.names) - set(leaf_names))
            raise ValueError(
                "树与序列的物种名称不一致。"
                f" 仅树中存在: {missing or '无'}；仅序列中存在: {extra or '无'}。"
            )
        order = [data.names.index(name) for name in leaf_names]
        data = AlignmentData(
            names=leaf_names,
            states=data.states[order],
            n_sites=data.n_sites,
            source=data.source,
        )
    if np.any(data.states >= model.n_states):
        raise ValueError("序列状态编码超出模型的状态空间。")
    return data


class TreeLikelihood:
    """Pruning likelihood evaluator for one model/tree/alignment combination."""

    def __init__(self, tree: TreeNode, alignment: AlignmentData, model: CodonModel) -> None:
        self.tree = ensure_tree(tree)
        self.alignment = alignment
        self.model = model
        self.leaf_names = [leaf.name for leaf in self.tree.leaves()]
        if set(self.leaf_names) != set(alignment.names):
            raise ValueError("树与比对数据的叶节点名称不一致。")
        order = [alignment.names.index(name) for name in self.leaf_names]
        self.states = alignment.states[order]
        self.patterns, self.counts = self._compress(self.states)
        self.branch_matrices: dict[str, np.ndarray] = {}
        for node in self.tree.preorder():
            if node is self.tree:
                continue
            self.branch_matrices[node.name] = model.calculate_transition_matrix(float(node.length))
        self.leaf_index = {leaf.name: i for i, leaf in enumerate(self.tree.leaves())}
        self._result: LikelihoodResult | None = None

    @staticmethod
    def _compress(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        patterns: dict[tuple[int, ...], int] = {}
        for site in range(states.shape[1]):
            key = tuple(int(v) for v in states[:, site])
            patterns[key] = patterns.get(key, 0) + 1
        keys = list(patterns)
        matrix = np.asarray(keys, dtype=int).reshape(len(keys), states.shape[0])
        counts = np.asarray([patterns[k] for k in keys], dtype=int)
        return matrix, counts

    def _leaf_message(self, leaf_name: str) -> np.ndarray:
        n_pat = self.patterns.shape[0]
        out = np.ones((n_pat, self.model.n_states), dtype=float)
        observed = self.patterns[:, self.leaf_index[leaf_name]]
        rows = np.where(observed >= 0)[0]
        if rows.size:
            out[rows] = 0.0
            out[rows, observed[rows]] = 1.0
        return out

    def evaluate(self) -> LikelihoodResult:
        if self._result is not None:
            return self._result
        n_pat = self.patterns.shape[0]
        n_state = self.model.n_states
        messages: dict[str, np.ndarray] = {}
        log_scales = np.zeros(n_pat, dtype=float)

        for node in self.tree.postorder():
            if node.is_leaf:
                messages[node.name] = self._leaf_message(node.name)
                continue
            msg = np.ones((n_pat, n_state), dtype=float)
            for child in node.children:
                child_msg = messages[child.name]
                p = self.branch_matrices[child.name]
                # L_parent(i) = product_child sum_j P_ij L_child(j)
                contribution = child_msg @ p.T
                msg *= contribution
            scale = np.max(msg, axis=1)
            bad = scale <= 0
            if np.any(bad):
                raise ValueError("部分位点的条件似然为零；请检查树、模型频率和缺失数据。")
            log_scales += np.log(scale)
            msg /= scale[:, None]
            messages[node.name] = msg

        pi = self.model.stationary_frequencies
        root_lik = messages[self.tree.name] @ pi
        root_lik = np.clip(root_lik, 1e-300, None)
        pattern_log_lik = np.log(root_lik) + log_scales
        log_likelihood = float(np.dot(self.counts, pattern_log_lik))
        site_ll = np.repeat(pattern_log_lik, self.counts)
        self._result = LikelihoodResult(
            log_likelihood=log_likelihood,
            n_sites=int(self.alignment.n_sites),
            n_patterns=int(n_pat),
            n_taxa=int(self.alignment.n_taxa),
            site_log_likelihoods=site_ll,
            pattern_log_likelihoods=pattern_log_lik,
            pattern_counts=self.counts.copy(),
            tree_newick=self.tree.to_newick(),
        )
        return self._result

    @property
    def log_likelihood(self) -> float:
        return self.evaluate().log_likelihood

    def site_log_likelihood_original_order(self) -> np.ndarray:
        """Site log-likelihoods in the original alignment column order."""
        pattern_map = {tuple(int(v) for v in row): i for i, row in enumerate(self.patterns)}
        ll = self.evaluate()
        out = np.empty(self.alignment.n_sites, dtype=float)
        for site in range(self.alignment.n_sites):
            key = tuple(int(v) for v in self.states[:, site])
            out[site] = ll.pattern_log_likelihoods[pattern_map[key]]
        return out


def log_likelihood(
    model: CodonModel,
    tree: TreeNode,
    sequences: Any,
    *,
    alignment_data: AlignmentData | None = None,
) -> float:
    data = alignment_data or coerce_alignment(sequences, model, tree)
    return TreeLikelihood(tree, data, model).log_likelihood



