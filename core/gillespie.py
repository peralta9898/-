"""Exact continuous-time Gillespie simulation of codon evolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .codon_space import CodonSpace
from .genetic_code import normalize_codon
from .model_base import CodonModel
from .mutation_classifier import classify_substitution


@dataclass
class EventRecord:
    site: int
    event_index: int
    time: float
    wait: float
    from_codon: str
    to_codon: str
    hamming_distance: int
    positions: tuple[int, ...]
    n_transitions: int
    n_transversions: int
    synonymous: bool
    event_level: str
    change_type: str
    amino_acid_from: str
    amino_acid_to: str

    def to_dict(self) -> dict[str, object]:
        return {
            "site": self.site + 1,
            "event_index": self.event_index + 1,
            "time": self.time,
            "wait": self.wait,
            "from_codon": self.from_codon,
            "to_codon": self.to_codon,
            "hamming_distance": self.hamming_distance,
            "event_level": self.event_level,
            "positions_1based": list(self.positions),
            "n_transitions": self.n_transitions,
            "n_transversions": self.n_transversions,
            "synonymous": self.synonymous,
            "change_type": self.change_type,
            "aa_from": self.amino_acid_from,
            "aa_to": self.amino_acid_to,
        }


@dataclass
class CodonTrajectory:
    start_codon: str
    final_codon: str
    requested_time: float
    elapsed_time: float
    events: list[EventRecord] = field(default_factory=list)
    site: int = 0
    stopped_early: bool = False

    @property
    def n_events(self) -> int:
        return len(self.events)


@dataclass
class SequenceTrajectory:
    start_codons: list[str]
    final_codons: list[str]
    requested_time: float
    trajectories: list[CodonTrajectory]

    @property
    def events(self) -> list[EventRecord]:
        out: list[EventRecord] = []
        for trajectory in self.trajectories:
            out.extend(trajectory.events)
        return sorted(out, key=lambda e: (e.time, e.site, e.event_index))

    @property
    def n_events(self) -> int:
        return sum(t.n_events for t in self.trajectories)

    @property
    def final_sequence(self) -> str:
        return "".join(self.final_codons)

    @property
    def start_sequence(self) -> str:
        return "".join(self.start_codons)


def parse_codon_sequence(sequence: str | Sequence[str], space: CodonSpace) -> list[str]:
    """Parse a nucleotide string or codon list into validated sense codons."""
    if isinstance(sequence, str):
        text = "".join(str(sequence).split()).upper().replace("U", "T")
        if len(text) % 3 != 0:
            raise ValueError(f"序列长度 {len(text)} 不是 3 的倍数。")
        codons = [normalize_codon(text[i:i + 3]) for i in range(0, len(text), 3)]
    else:
        codons = [normalize_codon(str(c)) for c in sequence]
    if not codons:
        raise ValueError("序列不能为空。")
    for i, codon in enumerate(codons):
        if codon in space.stop_codons:
            raise ValueError(f"第 {i + 1} 个密码子 {codon} 是终止密码子，不能进入有义状态空间。")
        if codon not in space.index_map:
            raise ValueError(f"第 {i + 1} 个密码子 {codon!r} 不是合法有义密码子。")
    return codons


class GillespieSimulator:
    """Exact CTMC simulation, including direct Q2/Q3 jump annotations."""

    def __init__(
        self,
        model: CodonModel,
        rng: np.random.Generator | int | None = None,
        max_events: int = 100_000,
    ) -> None:
        self.model = model
        self.rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.max_events = int(max_events)
        self.q = model.build_rate_matrix(normalize=True)

    def simulate_codon(
        self,
        start_codon: str,
        time: float,
        site: int = 0,
    ) -> CodonTrajectory:
        if not np.isfinite(time) or time < 0:
            raise ValueError("演化时间必须为有限非负数。")
        start = normalize_codon(start_codon)
        if start in self.model.space.stop_codons:
            raise ValueError(f"{start} 是终止密码子，不能作为模拟起点。")
        state = self.model.space.index(start)
        current_time = 0.0
        events: list[EventRecord] = []
        stopped = False
        while len(events) < self.max_events:
            lam = -float(self.q[state, state])
            if lam <= 1e-15:
                break
            wait = float(self.rng.exponential(1.0 / lam))
            if current_time + wait > time:
                break
            current_time += wait
            probs = self.q[state].copy()
            probs[state] = 0.0
            probs = np.clip(probs, 0.0, None)
            total = probs.sum()
            if total <= 0:
                break
            probs /= total
            new_state = int(self.rng.choice(self.model.n_states, p=probs))
            if new_state == state:
                continue
            from_codon = self.model.space.codon(state)
            to_codon = self.model.space.codon(new_state)
            klass = classify_substitution(from_codon, to_codon, self.model.space.code)
            events.append(EventRecord(
                site=site,
                event_index=len(events),
                time=current_time,
                wait=wait,
                from_codon=from_codon,
                to_codon=to_codon,
                hamming_distance=klass.distance,
                positions=klass.positions,
                n_transitions=klass.n_transitions,
                n_transversions=klass.n_transversions,
                synonymous=klass.synonymous,
                event_level=klass.event_level,
                change_type=klass.change_type,
                amino_acid_from=klass.amino_acid_from,
                amino_acid_to=klass.amino_acid_to,
            ))
            state = new_state
        else:
            stopped = True
        final = self.model.space.codon(state)
        return CodonTrajectory(
            start_codon=start,
            final_codon=final,
            requested_time=float(time),
            elapsed_time=current_time,
            events=events,
            site=site,
            stopped_early=stopped,
        )

    def simulate_sequence(
        self,
        sequence: str | Sequence[str],
        time: float,
    ) -> SequenceTrajectory:
        codons = parse_codon_sequence(sequence, self.model.space)
        trajectories = [
            self.simulate_codon(codon, time, site=i)
            for i, codon in enumerate(codons)
        ]
        return SequenceTrajectory(
            start_codons=codons,
            final_codons=[t.final_codon for t in trajectories],
            requested_time=float(time),
            trajectories=trajectories,
        )


def simulate_gillespie(
    model: CodonModel,
    sequence: str | Sequence[str],
    time: float,
    rng: np.random.Generator | int | None = None,
    max_events: int = 100_000,
) -> SequenceTrajectory:
    return GillespieSimulator(model, rng=rng, max_events=max_events).simulate_sequence(sequence, time)
