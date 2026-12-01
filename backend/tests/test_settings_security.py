import pytest
from pydantic import ValidationError

from backend.app.core.config import Settings


def test_admin_credentials_are_not_hardcoded_by_default():
    settings = Settings(_env_file=None)

    assert settings.ADMIN_PASSWORD is None
    assert settings.ADMIN_JWT_SECRET is None


def test_decoded_image_pixel_limit_has_a_safe_default():
    settings = Settings(_env_file=None)

    assert settings.MAX_IMAGE_PIXELS == 40_000_000


@pytest.mark.parametrize("value", [0, -1])
def test_decoded_image_pixel_limit_must_be_positive(value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, MAX_IMAGE_PIXELS=value)
