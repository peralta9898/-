from __future__ import annotations

import numpy as np

from core.evolution_simulator import simulate_sequence
from core.model_mnv import CESMNVModel
from visualization.evolution_animation import event_timeline_figure, sequence_animation_figure
from visualization.matrix_heatmap import rate_matrix_figure
from visualization.phylogeny_plot import tree_figure
from visualization.probability_plot import grouped_probability_figure, target_probability_bar


def test_heatmap_figure(uniform_model):
    fig = rate_matrix_figure(uniform_model.build_rate_matrix(), uniform_model, dark=False)
    assert len(fig.data) >= 1
    assert fig.data[0].z.shape == (61, 61)


def test_probability_figures(uniform_model):
    bar = target_probability_bar(uniform_model, "AAA", 0.2)
    grouped = grouped_probability_figure(uniform_model, "AAA", 0.2)
    assert len(bar.data) == 1
    assert len(grouped.data) == 1


def test_tree_figure(small_tree):
    fig = tree_figure(small_tree, dark=True)
    assert len(fig.data) > 0


def test_animation_figures(space):
    model = CESMNVModel(
        space=space, r1=1.0, r2=0.0, r3=0.0,
        frequencies=np.full(space.n_states, 1 / space.n_states),
    )
    result = simulate_sequence(model, "AAA" * 20, 2.0, rng=5, method="gillespie")
    timeline = event_timeline_figure([e.to_dict() for e in result.events], dark=False)
    animation = sequence_animation_figure(result, dark=False)
    assert len(timeline.data) >= 1
    assert len(animation.frames) >= 1
