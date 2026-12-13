"""
Shared test setup.

SAFETY: block the real Adzuna API in every test. Your laptop has real keys in .env,
so without this a test could silently spend your free quota. Tests that need the
API install their own fake client with monkeypatch.
"""

import pytest

import tools.jobs_api as jobs_api


class _NoNetworkClient:
    def start_run(self):
        raise RuntimeError("Real Adzuna API is disabled in tests")

    def search(self, *args, **kwargs):
        raise RuntimeError("Real Adzuna API is disabled in tests")


@pytest.fixture(autouse=True)
def block_real_jobs_api(monkeypatch):
    monkeypatch.setattr(jobs_api, "get_client", lambda: _NoNetworkClient())


@pytest.fixture(autouse=True)
def outputs_to_tmp(monkeypatch, tmp_path):
    """Brief files written by tests go to a temporary folder, never into the project."""
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
