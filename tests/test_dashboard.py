"""Renders every tab; skipped until the authors' data has been downloaded."""
import pytest
from streamlit.testing.v1 import AppTest

from se import config


@pytest.mark.skipif(not config.AUTHORS.exists(), reason="authors' data not downloaded")
def test_dashboard_renders_for_every_source():
    at = AppTest.from_file(str(config.ROOT / "app" / "dashboard.py"), default_timeout=600).run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    options = at.sidebar.selectbox[0].options
    assert len(options) >= 4
    for index in range(len(options)):
        at.sidebar.selectbox[0].select_index(index).run()
        assert not at.exception, (options[index], at.exception)
