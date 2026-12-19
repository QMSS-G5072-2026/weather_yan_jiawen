"""Tests for QMSS G5072 Homework 6 weather station utilities."""
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from weather_jy3680.weather_jy3680 import (celsius_to_fahrenheit, clean_readings, heat_alert,
                     run_pipeline, summarize_temperatures)

# PART 1: UNIT TESTS
@pytest.mark.parametrize("celsius, expected", [
    (0, 32), (100, 212), (-40, -40), (37, 98.6), (-273.15, -459.67)
])
def test_celsius_to_fahrenheit(celsius, expected):
    """Check conversion at familiar temperatures and absolute zero."""
    assert celsius_to_fahrenheit(celsius) == pytest.approx(expected)

@pytest.mark.parametrize("bad_input, expected_error", [
    ("37", TypeError), (None, TypeError), (True, TypeError),
    (-273.16, ValueError)
])
def test_celsius_to_fahrenheit_invalid(bad_input, expected_error):
    """Reject nonnumeric inputs and temperatures below absolute zero."""
    with pytest.raises(expected_error):
        celsius_to_fahrenheit(bad_input)

def test_summarize_temperatures():
    """Ignore one NaN and verify all four summary statistics."""
    # Arrange
    temps = [10.0, float("nan"), 20.0]
    # Act
    result = summarize_temperatures(temps)
    # Assert
    assert set(result) == {"mean", "min", "max", "n_missing"}
    assert result["mean"] == pytest.approx(15.0)
    assert result["min"] == pytest.approx(10.0)
    assert result["max"] == pytest.approx(20.0)
    assert result["n_missing"] == 1

# PART 2: FIXTURES
@pytest.fixture
def raw_readings():
    """Provide unsorted station readings with missing and invalid temperatures."""
    return pd.DataFrame({
        "station": ["JFK", "CPK", "JFK", "CPK", "LGA"],
        "date": ["2026-07-02", "2026-07-01", "2026-07-01", "2026-07-02", "2026-07-01"],
        "temp_c": [30.0, 25.0, float("nan"), 999.0, 28.0],
    })

def test_raw_readings_fixture(raw_readings):
    """Check fixture columns, row count, and missing readings."""
    assert list(raw_readings.columns) == ["station", "date", "temp_c"]
    assert len(raw_readings) == 5
    assert raw_readings["temp_c"].isna().sum() == 1

# PART 3: DATAFRAMES
def test_clean_readings(raw_readings):
    """Verify invalid readings are removed and valid rows sorted and converted."""
    expected = pd.DataFrame({
        "station": ["CPK", "JFK", "LGA"],
        "date": ["2026-07-01", "2026-07-02", "2026-07-01"],
        "temp_c": [25.0, 30.0, 28.0],
        "temp_f": [77.0, 86.0, 82.4],
    })
    actual = clean_readings(raw_readings)
    assert_frame_equal(actual, expected)

# PART 4: MOCKING
@pytest.mark.parametrize("forecast_high, expected", [
    (-5.0, "cold warning"), (0.0, "cold warning"),
    (15.0, "normal"), (29.9, "normal"),
    (30.0, "heat warning"), (35.0, "heat warning"),
])
def test_heat_alert(mocker, forecast_high, expected):
    """Classify mocked forecast highs without making network requests."""
    mocked_fetch = mocker.patch("weather_jy3680.weather_jy3680.fetch_forecast", return_value=forecast_high)
    assert heat_alert("New York") == expected
    mocked_fetch.assert_called_once_with("New York")

# PART 5: INTEGRATION
def test_run_pipeline_end_to_end(tmp_path, raw_readings):
    """Verify the CSV load-clean-save pipeline end to end."""
    input_path = tmp_path / "raw.csv"
    output_path = tmp_path / "cleaned.csv"
    raw_readings.to_csv(input_path, index=False)
    run_pipeline(input_path, output_path)
    assert output_path.exists()
    actual = pd.read_csv(output_path)
    expected = pd.DataFrame({
        "station": ["CPK", "JFK", "LGA"],
        "date": ["2026-07-01", "2026-07-02", "2026-07-01"],
        "temp_c": [25.0, 30.0, 28.0],
        "temp_f": [77.0, 86.0, 82.4],
    })
    assert_frame_equal(actual, expected)
