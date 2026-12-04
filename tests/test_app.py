"""Run the Streamlit app headlessly and interact with it as a user would."""

import pytest
from streamlit.testing.v1 import AppTest

from turbineiq.config import FEATURE_COLUMNS, PROJECT_ROOT, TARGETS
from turbineiq.modelling import load_model_bundle

TIMEOUT = 120


@pytest.fixture
def app():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


def page_text(at) -> str:
    return " ".join(m.value for m in at.markdown) + " " + " ".join(c.value for c in at.caption)


def predict(at, choice=None):
    if choice is not None:
        at.segmented_control(key="target_choice").set_value(choice)
    at.button(key="predict_btn").click().run()
    assert not at.exception, at.exception
    return page_text(at)


def test_app_renders_all_sections(app):
    text = page_text(app)
    for title in ("Predict emissions", "Emissions history", "How accurate are the predictions?"):
        assert title in text
    assert "36,726 hourly readings" in text
    assert not app.error


def test_no_prediction_until_button_pressed(app):
    text = page_text(app)
    assert "Your prediction will appear here" in text
    assert 'class="tiq-result"' not in text


def test_predict_both_shows_two_results_with_measured_values(app):
    text = predict(app, "Both")
    assert "Nitrogen oxides (NOx)" in text and "Carbon monoxide (CO)" in text
    assert text.count("Actually measured") == 2
    assert "not instrument readings" in text


@pytest.mark.parametrize("choice, shown, hidden", [("NOx", "Nitrogen oxides", "Carbon monoxide"),
                                                   ("CO", "Carbon monoxide", "Nitrogen oxides")])
def test_predict_single_emission(app, choice, shown, hidden):
    text = predict(app, choice)
    assert f"{shown} (" in text
    assert f"{hidden} (" not in text


def test_editing_inputs_does_not_predict_until_button_pressed(app):
    predict(app)
    app.number_input(key="in_ambient_humidity").increment().run()
    # The form holds the edit until Predict is pressed: the old result stays.
    assert "Actually measured" in page_text(app)
    app.number_input(key="in_ambient_humidity").increment()
    text = predict(app)  # edit + Predict in the same interaction
    assert "Actually measured" not in text
    assert "no measured value to compare with" in text


def test_unusual_input_shows_plain_warning(app):
    bundle = load_model_bundle(TARGETS["nox"]["model_path"])
    for col in FEATURE_COLUMNS:
        widget = app.number_input(key=f"in_{col}")
        if widget.min < bundle["input_ranges"][col][0] - 1e-9:
            widget.set_value(widget.min)
            break
    else:
        pytest.skip("no input can go below the training range")
    predict(app, "NOx")
    assert any("Unusual conditions" in w.value for w in app.warning)


def test_fill_with_real_reading_clears_old_result(app):
    predict(app)
    app.button(key="load_btn").click().run()
    assert not app.exception
    assert "Your prediction will appear here" in page_text(app)
    assert "Actually measured" in predict(app)


@pytest.mark.parametrize("emission, hours_text", [("NOx", "of 7,384 hours"), ("CO", "of 7,384 hours")])
def test_history_filters(app, emission, hours_text):
    app.pills(key="history_target").set_value(emission)
    app.pills(key="history_year").set_value(2015).run()
    assert not app.exception
    text = page_text(app)
    assert hours_text in text and f"Average {emission}" in text


def test_history_cleared_selection_falls_back(app):
    app.pills(key="history_year").set_value(None).run()
    assert not app.exception
    assert "of 36,726 hours" in page_text(app)


def test_accuracy_switches_to_co(app):
    app.pills(key="accuracy_target").set_value("CO").run()
    assert not app.exception
    assert "Within ±2 mg/m³" in page_text(app)
