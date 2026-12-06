from __future__ import annotations

from pathlib import Path
from subprocess import CompletedProcess

import analysis.phylogenetics as phylo
from analysis.phylogenetics import (
    infer_tree,
    neighbor_joining_tree,
    nj_tree_with_bootstrap,
    parse_iqtree_log,
    robinson_foulds,
    run_iqtree,
)
from core.tree import from_newick


def test_neighbor_joining_tree(small_alignment):
    tree = neighbor_joining_tree(small_alignment)
    assert set(tree.leaf_names()) == set(small_alignment.names)
    assert len(tree.leaves()) == 3
    assert all(node.length >= 0 for node in tree.preorder() if node is not tree)


def test_nj_bootstrap(small_alignment):
    tree, support, result = nj_tree_with_bootstrap(
        small_alignment, n_bootstrap=20, seed=4,
    )
    assert result.success
    assert set(tree.leaf_names()) == set(small_alignment.names)
    assert all(0 <= v <= 100 for v in support.values())


def test_robinson_foulds_self(small_alignment):
    tree = neighbor_joining_tree(small_alignment)
    result = robinson_foulds(tree, tree)
    assert result["rf_distance"] == 0
    assert result["normalized_rf"] == 0


def test_iqtree_missing_is_graceful(monkeypatch, small_alignment):
    monkeypatch.setattr(phylo, "iqtree_executable", lambda: None)
    result = run_iqtree(small_alignment, require_available=False)
    assert not result.success
    assert "IQ-TREE" in result.message
    assert result.tree is None


def test_infer_tree_falls_back_to_nj(monkeypatch, small_alignment):
    monkeypatch.setattr(phylo, "iqtree_executable", lambda: None)
    result = infer_tree(small_alignment, method="auto", bootstrap=10)
    assert result.success
    assert result.tree is not None
    assert "NJ" in result.method


def test_iqtree_bootstrap_flag_and_paths(monkeypatch, small_alignment, tmp_path):
    def fake_run(cmd, **kwargs):
        prefix = Path(cmd[cmd.index("--prefix") + 1])
        Path(str(prefix) + ".treefile").write_text(
            "((A:0.1,B:0.1):0.2,C:0.3);", encoding="utf-8"
        )
        return CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(phylo.subprocess, "run", fake_run)
    result = phylo.run_iqtree(
        small_alignment, workdir=tmp_path, prefix="fake",
        model="GY", frequency="F3X4", bootstrap=20,
        iqtree_path="fake-iqtree", require_available=True,
    )
    assert result.success
    assert "-b" in result.command
    assert "20" in result.command
    assert result.tree is not None
    assert result.treefile_path and Path(result.treefile_path).exists()


def test_iqtree_log_parser(tmp_path):
    log = tmp_path / "test.log"
    log.write_text(
        "Best-fit model according to BIC: GY+F3X4\n"
        "Log-likelihood: -123.45\n"
        "AIC: 260.9\n",
        encoding="utf-8",
    )
    parsed = parse_iqtree_log(log)
    assert "Best-fit model" in parsed
    assert parsed["Log-likelihood"] == "Log-likelihood: -123.45"


def test_tree_round_trip():
    tree = from_newick("((A:0.1,B:0.2):0.3,C:0.4);")
    text = tree.to_newick()
    again = from_newick(text)
    assert again.leaf_names() == tree.leaf_names()
