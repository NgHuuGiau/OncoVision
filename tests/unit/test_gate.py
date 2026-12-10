import pytest

from medical.exceptions import TargetNotAllowedError
from medical.pipeline.gate import check_allowed

ALLOWED = {"brain": {"modalities": ["mri"]}}


def test_rejects_missing_target():
    with pytest.raises(TargetNotAllowedError, match="Chưa chọn nhóm"):
        check_allowed(ALLOWED, "", "mri")


def test_rejects_none_target():
    with pytest.raises(TargetNotAllowedError):
        check_allowed(ALLOWED, None, "mri")


def test_rejects_unknown_target():
    with pytest.raises(TargetNotAllowedError, match="chưa được hỗ trợ"):
        check_allowed(ALLOWED, "lung", "ct")


def test_rejects_wrong_modality():
    with pytest.raises(TargetNotAllowedError, match="CT chưa được hỗ trợ cho 'brain'"):
        check_allowed(ALLOWED, "brain", "ct")


def test_allows_brain_mri_any_case():
    check_allowed(ALLOWED, " Brain ", "MRI")


def test_allows_empty_modality():
    check_allowed(ALLOWED, "brain", "")


def test_accepts_plain_list_modality_format():
    """Config dạng {target: [modalities]} cũng phải hoạt động."""
    check_allowed({"brain": ["mri"]}, "brain", "mri")
    with pytest.raises(TargetNotAllowedError, match="CT chưa được hỗ trợ"):
        check_allowed({"brain": ["mri"]}, "brain", "ct")
