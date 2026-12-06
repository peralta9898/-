from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_app_renders_dashboard():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert len(at.sidebar.radio) == 1


def test_streamlit_app_navigates_to_matrix_page():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value("密码子矩阵实验室")
    at.run()
    assert not at.exception


def test_optional_access_password_gate(monkeypatch):
    monkeypatch.setenv("CES_ACCESS_PASSWORD", "pytest-secret")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert len(at.sidebar.radio) == 0
    assert any("进入 CES Pro" in button.label for button in at.button)
    at.text_input[0].set_value("pytest-secret")
    for button in at.button:
        if "进入 CES Pro" in button.label:
            button.click()
    at.run()
    assert not at.exception
    assert len(at.sidebar.radio) == 1
