"""Path setup for all tests: import project modules directly."""
import importlib
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))


@pytest.fixture
def cs(monkeypatch):
    """compare_samplers, with a stand-in for evaluation (torchmetrics) when absent."""
    for name in ['evaluation']:
        try:
            importlib.import_module(name)
        except ImportError:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.delitem(sys.modules, 'compare_samplers', raising=False)
    mod = importlib.import_module('compare_samplers')
    yield mod
    sys.modules.pop('compare_samplers', None)
