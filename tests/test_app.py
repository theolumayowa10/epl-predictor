"""Every page runs without an exception, and the main flow works."""
import pytest
from streamlit.testing.v1 import AppTest

from epl import config as C

PAGES = ["overview", "predictor", "teams", "performance", "history"]


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DB_PATH", tmp_path / "t.db")


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = AppTest.from_file(f"../app/views/{page}.py", default_timeout=90).run()
    assert not at.exception


def test_predict_then_history():
    at = AppTest.from_file("../app/views/predictor.py", default_timeout=90).run()
    at.button[0].click().run()
    assert not at.exception and "pred" in at.session_state
    assert at.session_state["pred"].probs.sum() == pytest.approx(1)
    for i, v in enumerate((2.0, 3.5, 4.0)):
        at.number_input[i].set_value(v)
    at.run()
    [b for b in at.button if b.label.startswith("Save these odds")][0].click().run()
    assert not at.exception
    h = AppTest.from_file("../app/views/history.py", default_timeout=90).run()
    assert not h.exception and any("saved odds" in m.value for m in h.markdown)
