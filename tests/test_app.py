"""Dashboard checks. They use the committed results and do not need the dataset."""

from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "results" / "test_models.csv").exists(), reason="results not generated"
)


@pytest.fixture(scope="module")
def app():
    return testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()


def test_every_tab_draws_without_errors(app):
    assert not app.exception
    assert not app.error
    assert len(app.tabs) == 8


def test_overview_shows_the_dataset_size(app):
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Participants"] == "30"
    assert metrics["Windows (2.56 s)"] == "10,299"


def test_changing_the_explained_activity_redraws(app):
    selector = next(s for s in app.selectbox if s.label == "Explain")
    selector.select("Standing").run()
    assert not app.exception
