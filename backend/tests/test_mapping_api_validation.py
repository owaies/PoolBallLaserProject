import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from backend.app.api import mapping as mapping_api
from backend.app.schemas.schemas import MappingRequest


def test_mapping_failure_returns_generic_client_error(monkeypatch):
    def raise_private_error(_pixel_x, _pixel_y):
        raise RuntimeError("private calibration path: /srv/private/camera.npy")

    monkeypatch.setattr(mapping_api.mapping_service, "map_coordinates", raise_private_error)

    with pytest.raises(HTTPException) as error:
        mapping_api.map_coordinates(MappingRequest(pixel_x=12, pixel_y=34))

    assert error.value.status_code == 500
    assert error.value.detail == "Coordinate mapping failed. Please try again later."
    assert "/srv/private" not in error.value.detail


@pytest.mark.parametrize("field", ["pixel_x", "pixel_y"])
@pytest.mark.parametrize("value", [-0.01, float("nan"), float("inf"), float("-inf")])
def test_mapping_request_rejects_negative_or_non_finite_coordinates(field, value):
    payload = {"pixel_x": 10, "pixel_y": 20}
    payload[field] = value

    with pytest.raises(ValidationError):
        MappingRequest(**payload)


def test_mapping_request_accepts_zero_pixel_coordinates():
    request = MappingRequest(pixel_x=0, pixel_y=0)

    assert request.pixel_x == 0
    assert request.pixel_y == 0
