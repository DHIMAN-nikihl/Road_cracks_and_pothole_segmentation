import cv2
import numpy as np
import pytest

from app.services.segmentation import SegmentationParams, segment_road_damage


def _with_shadow(road, blur_sigma):
    """Darken an elliptical area; a larger sigma gives a softer, shadow-like edge."""
    mask = np.zeros(road.shape[:2], dtype=np.float32)
    cv2.ellipse(mask, (300, 200), (170, 110), 0, 0, 360, 1.0, -1)
    if blur_sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), blur_sigma)
    shaded = road.astype(np.float32) * (1 - 0.65 * mask[..., None])
    return np.clip(shaded, 0, 255).astype(np.uint8)


class TestShadowRejection:
    def test_soft_edged_shadow_is_not_a_pothole(self, clean_road):
        image = _with_shadow(clean_road, blur_sigma=25)
        assert segment_road_damage(image).pothole_percent == 0

    def test_sharp_edged_dark_patch_is_a_pothole(self, clean_road):
        image = _with_shadow(clean_road, blur_sigma=0)
        assert segment_road_damage(image).pothole_percent > 10

    def test_shadow_is_flagged_when_the_filter_is_disabled(self, clean_road):
        image = _with_shadow(clean_road, blur_sigma=25)
        params = SegmentationParams(min_edge_sharpness=0)
        assert segment_road_damage(image, params).pothole_percent > 10

    def test_negative_min_edge_sharpness_is_rejected(self):
        with pytest.raises(ValueError, match="min_edge_sharpness"):
            SegmentationParams(min_edge_sharpness=-0.1)
