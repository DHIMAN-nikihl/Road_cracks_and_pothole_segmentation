import cv2
import numpy as np
import pytest


def _road(height=400, width=600, level=140, seed=0):
    """A flat grey 'asphalt' image with a little noise (BGR, uint8)."""
    rng = np.random.default_rng(seed)
    base = np.full((height, width, 3), level, dtype=np.uint8)
    noise = rng.normal(0, 4, (height, width, 1))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


@pytest.fixture
def clean_road():
    return _road()


@pytest.fixture
def road_with_crack():
    image = _road()
    cv2.line(image, (50, 200), (550, 210), (20, 20, 20), 3)
    return image


@pytest.fixture
def road_with_pothole():
    image = _road()
    cv2.circle(image, (300, 200), 80, (40, 40, 40), -1)
    return image


@pytest.fixture
def to_png_bytes():
    def encode(image):
        success, buffer = cv2.imencode(".png", image)
        assert success
        return buffer.tobytes()

    return encode
