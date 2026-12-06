"""Sequence-level and tree-level evolution simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .gillespie import EventRecord, GillespieSimulator, parse_codon_sequence
from .model_base import CodonModel
from .transition_matrix import sample_sequence
from .tree import TreeNode, ensure_tree


@dataclass
class SequenceSimulationResult:
    model_name: str
    method: str
    time: float
    start_codons: list[str]
    final_codons: list[str]
    events: list[EventRecord] = field(default_factory=list)
    probabilities: np.ndarray | None = field(default=None, repr=False)
    seed: int | None = None
    synthetic: bool = True

    @property
    def start_sequence(self) -> str:
        return "".join(self.start_codons)

    @property
    def final_sequence(self) -> str:
        return "".join(self.final_codons)

    @property
    def n_sites(self) -> int:
        return len(self.start_codons)

    @property
    def n_events(self) -> int:
        return len(self.events)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "method": self.method,
            "time": float(self.time),
            "seed": self.seed,
            "n_sites": self.n_sites,
            "n_events": self.n_events,
            "start_sequence": self.start_sequence,
            "final_sequence": self.final_sequence,
            "events": [e.to_dict() for e in self.events],
            "synthetic": True,
        }


@dataclass
class TreeSimulationResult:
    tree: TreeNode
    root_codons: list[str]
    node_codons: dict[str, list[str]]
    events: list[dict[str, Any]]
    branch_stats: list[dict[str, Any]]
    model_names: dict[str, str]
    seed: int | None = None
    synthetic: bool = True

    @property
    def leaf_sequences(self) -> dict[str, str]:
        return {
            leaf.name: "".join(self.node_codons[leaf.name])
            for leaf in self.tree.leaves()
        }

    @property
    def ancestral_sequences(self) -> dict[str, str]:
        return {
            node.name: "".join(codons)
            for node, codons in ((n, self.node_codons[n.name]) for n in self.tree.internal_nodes())
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "tree_newick": self.tree.to_newick(),
            "root_sequence": "".join(self.root_codons),
            "leaf_sequences": self.leaf_sequences,
            "ancestral_sequences": self.ancestral_sequences,
            "events": self.events,
            "branch_stats": self.branch_stats,
            "model_names": self.model_names,
            "seed": self.seed,
            "synthetic": True,
        }


def _make_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def simulate_sequence(
    model: CodonModel,
    sequence: str | Sequence[str],
    time: float,
    rng: np.random.Generator | int | None = None,
    method: str = "gillespie",
    **_: Any,
) -> SequenceSimulationResult:
    """Simulate one sequence by Gillespie or by P(t) sampling."""
    method_norm = str(method).lower()
    generator = _make_rng(rng)
    start = parse_codon_sequence(sequence, model.space)
    if method_norm in ("gillespie", "exact", "ctmc"):
        trajectory = GillespieSimulator(model, rng=generator).simulate_sequence(start, time)
        return SequenceSimulationResult(
            model_name=model.name,
            method="gillespie",
            time=float(time),
            start_codons=start,
            final_codons=trajectory.final_codons,
            events=trajectory.events,
            seed=None if isinstance(rng, np.random.Generator) else rng,
        )
    if method_norm in ("matrix", "probability", "mc", "monte-carlo"):
        final, probs = sample_sequence(model, start, time, generator)
        return SequenceSimulationResult(
            model_name=model.name,
            method="matrix",
            time=float(time),
            start_codons=start,
            final_codons=final,
            probabilities=probs,
            seed=None if isinstance(rng, np.random.Generator) else rng,
        )
    raise ValueError("method 必须为 'gillespie' 或 'matrix'。")


def simulate_tree(
    tree: TreeNode | str,
    root_sequence: str | Sequence[str] | None,
    models: CodonModel | Mapping[str, CodonModel],
    rng: np.random.Generator | int | None = None,
    n_sites: int = 1,
) -> TreeSimulationResult:
    """Simulate codon sequences down a tree, allowing a model per branch."""
    tree = ensure_tree(tree)
    generator = _make_rng(rng)
    seed = None if isinstance(rng, np.random.Generator) else rng
    if isinstance(models, CodonModel):
        default_model = models
        branch_models: dict[str, CodonModel] = {}
    else:
        branch_models = {str(k): v for k, v in models.items()}
        if not branch_models:
            raise ValueError("branch model mapping 不能为空。")
        default_model = next(iter(branch_models.values()))
    all_models = [default_model, *branch_models.values()]
    if len({m.n_states for m in all_models}) != 1:
        raise ValueError("所有分支模型必须使用相同的密码子状态空间。")
    n_sites = 0
    if root_sequence is None:
        pi = default_model.stationary_frequencies
        n_sites = int(n_sites)
        if n_sites <= 0:
            raise ValueError("root_sequence 为空时 n_sites 必须为正整数。")
        root_indices = generator.choice(default_model.n_states, size=n_sites, p=pi)
        root_codons = [default_model.space.codon(int(i)) for i in root_indices]
    else:
        root_codons = parse_codon_sequence(root_sequence, default_model.space)
        n_sites = len(root_codons)

    node_codons: dict[str, list[str]] = {tree.name: list(root_codons)}
    node_start_times: dict[str, float] = {tree.name: 0.0}
    events: list[dict[str, Any]] = []
    branch_stats: list[dict[str, Any]] = []
    model_names: dict[str, str] = {tree.name: default_model.name}

    for parent in tree.preorder():
        parent_codons = node_codons[parent.name]
        for child in parent.children:
            model = branch_models.get(child.name, default_model)
            simulator = GillespieSimulator(model, rng=generator)
            trajectory = simulator.simulate_sequence(parent_codons, float(child.length))
            child_codons = list(trajectory.final_codons)
            node_codons[child.name] = child_codons
            node_start_times[child.name] = node_start_times[parent.name] + float(child.length)
            model_names[child.name] = model.name
            branch_events = []
            for event in trajectory.events:
                record = event.to_dict()
                record.update({
                    "branch": child.name,
                    "parent": parent.name,
                    "child": child.name,
                    "branch_length": float(child.length),
                    "branch_start_time": node_start_times[parent.name],
                    "absolute_time": node_start_times[parent.name] + float(event.time),
                    "model": model.name,
                })
                events.append(record)
                branch_events.append(record)
            counts = {
                "n_events": len(branch_events),
                "Q1": sum(e["event_level"] == "Q1" for e in branch_events),
                "Q2": sum(e["event_level"] == "Q2" for e in branch_events),
                "Q3": sum(e["event_level"] == "Q3" for e in branch_events),
                "synonymous": sum(bool(e["synonymous"]) for e in branch_events),
                "nonsynonymous": sum(not bool(e["synonymous"]) for e in branch_events),
                "transitions": sum(int(e["n_transitions"]) for e in branch_events),
                "transversions": sum(int(e["n_transversions"]) for e in branch_events),
            }
            observed_changes = sum(int(e["hamming_distance"]) for e in branch_events)
            branch_stats.append({
                "branch": child.name,
                "parent": parent.name,
                "child_is_leaf": child.is_leaf,
                "length": float(child.length),
                "model": model.name,
                "n_sites": len(parent_codons),
                "observed_changes": observed_changes,
                "changes_per_site": observed_changes / max(1, len(parent_codons)),
                **counts,
            })
    return TreeSimulationResult(
        tree=tree,
        root_codons=root_codons,
        node_codons=node_codons,
        events=events,
        branch_stats=branch_stats,
        model_names=model_names,
        seed=seed,
    )


def simulate_batch(
    model: CodonModel,
    sequence: str | Sequence[str],
    time: float,
    n_replicates: int,
    rng: np.random.Generator | int | None = None,
    method: str = "matrix",
) -> list[SequenceSimulationResult]:
    generator = _make_rng(rng)
    return [
        simulate_sequence(model, sequence, time, rng=generator, method=method)
        for _ in range(int(n_replicates))
    ]


def event_level_counts(events: list[EventRecord] | list[dict[str, Any]]) -> dict[str, int]:
    counts = {"Q1": 0, "Q2": 0, "Q3": 0}
    for event in events:
        level = event.event_level if isinstance(event, EventRecord) else event.get("event_level")
        if level in counts:
            counts[level] += 1
    return counts
