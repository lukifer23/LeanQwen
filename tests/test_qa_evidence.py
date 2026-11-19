"""Publisher-QA evidence v2 must never be a silent substitution for v1."""

import pytest

from qwenlean.training.qa_evidence import EVIDENCE, evidence, require_captured


def test_v1_is_retained_and_never_substituted():
    v1 = evidence('v1')
    assert v1.sha256 == '4ea90b1486ef0cb823e899b36b9c396a9f893b8ad8bf83bdec65a8555d1274cf'
    assert v1.status != 'captured_and_pinned'
    with pytest.raises(ValueError, match='not present and pinned'):
        require_captured('v1')


def test_v2_is_a_separate_captured_basis():
    v2 = require_captured('v2')
    assert v2.sha256 == '3a5b3ca33cf8813e73609e7503a23f5edc0628b5aa9398b8fd0024787ec5a7b3'
    assert v2.captured_utc and v2.note
    assert v2.sha256 != evidence('v1').sha256


def test_unknown_evidence_version_is_refused():
    with pytest.raises(ValueError, match='Unknown publisher QA evidence version'):
        evidence('v3')
    assert set(EVIDENCE) == {'v1', 'v2'}


def test_v2_default_path_is_not_the_v1_path():
    assert evidence('v2').path != evidence('v1').path
    assert evidence('v2').path.endswith('-v2.html')
