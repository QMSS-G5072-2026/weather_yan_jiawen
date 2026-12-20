# read version from installed package
from importlib.metadata import version
__version__ = version("weather_jy3680")
from .weather_jy3680 import (
    celsius_to_fahrenheit,
    summarize_temperatures,
    clean_readings,
)
