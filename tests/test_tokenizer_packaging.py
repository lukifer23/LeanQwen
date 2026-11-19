"""Packaging regression: Jinja2 must be a direct runtime dependency.

transformers 5.18.0 no longer declares jinja2, so the default dependency set
silently broke chat-template rendering and every real-tokenizer test.
"""

import importlib.util
import tomllib
from pathlib import Path

import pytest


def test_jinja2_is_declared_as_a_runtime_dependency():
    project = tomllib.loads(Path('pyproject.toml').read_text())
    dependencies = project['project']['dependencies']
    assert any(spec.lower().startswith('jinja2') for spec in dependencies)


def test_jinja2_is_importable_in_the_default_environment():
    assert importlib.util.find_spec('jinja2') is not None
    import jinja2

    assert jinja2.__version__


@pytest.mark.local_tokenizer
def test_real_tokenizer_renders_both_templates_without_duplicate_specials():
    from scripts.check_tokenizer_setup import inspect

    result = inspect()
    assert result['status'] == 'ok'
    assert len(result['eos_token_ids']) == 2
    assert result['template_sha256'] == (
        '273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80')
