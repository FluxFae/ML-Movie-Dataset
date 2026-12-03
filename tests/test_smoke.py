"""Smoke tests for package setup."""

from ml_movie_data import __version__


def test_package_version() -> None:
    assert __version__ == "0.1.0"
