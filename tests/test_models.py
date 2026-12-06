from __future__ import annotations

import numpy as np
import pytest

from core.model_factory import MODEL_SPECS, make_comparison_models, make_model, model_parameter_count
from core.model_gy94 import GY94Model
from core.model_mg94 import MG94Model
from core.model_mnv import CESMNVModel


def test_models_run_independently(space):
    freq = np.full(space.n_states, 1 / space.n_states)
    gy = GY94Model(space=space, frequencies=freq)
    mg = MG94Model(space=space, nucleotide_frequencies=np.full((3, 4), 0.25))
    mnv = CESMNVModel(space=space, frequencies=freq, r2=0.1, r3=0.01)
    for model in (gy, mg, mnv):
        q = model.build_rate_matrix()
        p = model.calculate_transition_matrix(0.3)
        assert q.shape == (61, 61)
        assert np.allclose(p.sum(axis=1), 1)
        desc = model.get_model_description()
        assert desc["implemented"] is True
        assert desc["n_states"] == 61
        assert "limitations" in desc


def test_model_descriptions_include_identifiability_warning():
    desc = CESMNVModel().get_model_description()
    assert "identifiability" in desc
    assert "不是" in desc["scientific_caution"]


def test_model_factory_presets(demo_alignment):
    models = make_comparison_models(demo_alignment)
    assert set(models) == {"A", "B", "C", "D", "E"}
    assert isinstance(models["A"], CESMNVModel)
    assert models["A"].r2 == 0.0 and models["A"].r3 == 0.0
    assert models["A"].free_parameter_names == ("kappa", "omega")
    assert models["B"].r3 == 0.0 and models["B"].r2 > 0
    assert models["B"].free_parameter_names == ("kappa", "omega", "r2_over_r1")
    assert models["C"].r3 > 0
    assert models["C"].free_parameter_names == ("kappa", "omega", "r2_over_r1", "r3_over_r1")
    assert isinstance(models["D"], GY94Model)
    assert isinstance(models["E"], MG94Model)
    assert model_parameter_count(models["D"]) == 62
    assert model_parameter_count(models["E"]) == 11


def test_make_model_frequency_modes(demo_alignment):
    empirical = make_model("C", demo_alignment, frequency_mode="empirical")
    f3x4 = make_model("C", demo_alignment, frequency_mode="f3x4")
    f1x4 = make_model("C", demo_alignment, frequency_mode="f1x4")
    assert empirical.frequencies.shape == (61,)
    assert f3x4.frequencies.shape == (61,)
    assert f1x4.frequencies.shape == (61,)
    assert not np.allclose(empirical.frequencies, f3x4.frequencies)
    assert abs(f3x4.frequencies.sum() - 1) < 1e-12


def test_clone_changes_only_requested_parameter(uniform_model):
    cloned = uniform_model.clone(r2=0.7, omega=0.9)
    assert cloned.r2 == 0.7
    assert cloned.omega == 0.9
    assert cloned.r3 == uniform_model.r3
    assert np.allclose(cloned.frequencies, uniform_model.frequencies)


def test_model_parameter_count_without_frequencies(demo_alignment):
    model = make_model("C", demo_alignment)
    assert model_parameter_count(model, count_frequencies=False) == 4
    assert model_parameter_count(model, count_frequencies=True) == 64
