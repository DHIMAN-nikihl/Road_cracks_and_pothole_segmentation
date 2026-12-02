import cv2
import numpy as np
import pytest

from app.services.segmentation import (
    SegmentationParams,
    _resize,
    segment_road_damage,
)


# ---------- SegmentationParams validation ----------
class TestSegmentationParams:
    def test_defaults_are_valid(self):
        params = SegmentationParams()
        assert params.blur_kernel % 2 == 1

    def test_even_blur_kernel_is_rejected(self):
        with pytest.raises(ValueError, match="odd"):
            SegmentationParams(blur_kernel=4)

    @pytest.mark.parametrize("alpha", [-0.1, 1.1])
    def test_overlay_alpha_outside_range_is_rejected(self, alpha):
        with pytest.raises(ValueError, match="between 0 and 1"):
            SegmentationParams(overlay_alpha=alpha)

    def test_negative_rim_max_cells_is_rejected(self):
        with pytest.raises(ValueError, match="rim_max_cells"):
            SegmentationParams(rim_max_cells=-1)

    @pytest.mark.parametrize("alpha", [0, 1])
    def test_overlay_alpha_boundaries_are_accepted(self, alpha):
        assert SegmentationParams(overlay_alpha=alpha).overlay_alpha == alpha


# ---------- Input validation ----------
class TestInputValidation:
    def test_empty_array_is_rejected(self):
        with pytest.raises(ValueError):
            segment_road_damage(np.zeros((0, 0, 3), dtype=np.uint8))

    def test_grayscale_image_is_rejected(self):
        with pytest.raises(ValueError, match="3-channel"):
            segment_road_damage(np.zeros((50, 50), dtype=np.uint8))

    def test_four_channel_image_is_rejected(self):
        with pytest.raises(ValueError, match="3-channel"):
            segment_road_damage(np.zeros((50, 50, 4), dtype=np.uint8))

    @pytest.mark.parametrize("bad_input", [None, "road.jpg", [[1, 2, 3]]])
    def test_non_array_input_is_rejected(self, bad_input):
        with pytest.raises(ValueError):
            segment_road_damage(bad_input)


# ---------- Resize ----------
class TestResize:
    def test_large_image_is_scaled_to_max_side(self):
        image = np.zeros((2000, 1000, 3), dtype=np.uint8)
        assert max(_resize(image, 800).shape[:2]) == 800

    def test_small_image_is_left_unchanged(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        assert _resize(image, 800).shape == image.shape

    def test_extreme_aspect_ratio_never_collapses_to_zero(self):
        image = np.zeros((10, 5000, 3), dtype=np.uint8)
        assert min(_resize(image, 800).shape[:2]) >= 1


# ---------- Detection behaviour ----------
class TestDetection:
    def test_clean_road_has_no_damage(self, clean_road):
        result = segment_road_damage(clean_road)
        assert result.crack_percent == 0
        assert result.pothole_percent == 0

    def test_thin_dark_line_is_detected_as_crack(self, road_with_crack):
        result = segment_road_damage(road_with_crack)
        assert result.crack_percent > 0.5
        assert result.pothole_percent == 0

    def test_large_dark_patch_is_detected_as_pothole(self, road_with_pothole):
        result = segment_road_damage(road_with_pothole)
        # circle radius 80 on a 600x400 image is about 8.4% of the area
        assert result.pothole_percent == pytest.approx(8.4, abs=1.5)
        assert result.crack_percent == 0

    def test_pothole_and_crack_are_reported_separately(self, road_with_pothole):
        cv2.line(road_with_pothole, (20, 50), (580, 60), (20, 20, 20), 3)
        result = segment_road_damage(road_with_pothole)
        assert result.crack_percent > 0.5
        assert result.pothole_percent > 5

    def test_masks_never_overlap(self, road_with_pothole):
        result = segment_road_damage(road_with_pothole)
        both = (result.crack_mask > 0) & (result.pothole_mask > 0)
        assert not both.any()

    def test_gentle_lighting_gradient_is_not_damage(self, clean_road):
        gradient = np.linspace(0, -30, clean_road.shape[1])[None, :, None]
        image = np.clip(clean_road + gradient, 0, 255).astype(np.uint8)
        result = segment_road_damage(image)
        assert result.pothole_percent == 0

    def test_pit_with_thick_dark_rim_is_detected_as_pothole(self, clean_road):
        cv2.circle(clean_road, (300, 200), 110, (20, 20, 20), 16)  # dark rim
        cv2.circle(clean_road, (300, 200), 95, (120, 115, 110), -1)  # bright inside
        result = segment_road_damage(clean_road)
        assert result.pothole_percent > 10

    def test_grid_of_thin_cracks_is_not_a_pothole(self, clean_road):
        for x in range(0, 600, 60):
            cv2.line(clean_road, (x, 0), (x, 400), (25, 25, 25), 4)
        for y in range(0, 400, 50):
            cv2.line(clean_road, (0, y), (600, y), (25, 25, 25), 4)
        result = segment_road_damage(clean_road)
        assert result.pothole_percent == 0

    @pytest.mark.parametrize("width", [4, 6, 8])
    def test_crack_network_of_any_width_is_not_a_pothole(self, clean_road, width):
        for x in range(0, 600, 60):
            cv2.line(clean_road, (x, 0), (x, 400), (25, 25, 25), width)
        for y in range(0, 400, 50):
            cv2.line(clean_road, (0, y), (600, y), (25, 25, 25), width)
        assert segment_road_damage(clean_road).pothole_percent == 0

    def test_higher_min_drop_ignores_a_faint_patch(self, clean_road):
        cv2.circle(clean_road, (300, 200), 80, (100, 100, 100), -1)  # only ~40 darker
        strict = SegmentationParams(pothole_min_drop=80)
        assert segment_road_damage(clean_road, strict).pothole_percent == 0


# ---------- Output contract ----------
class TestOutputContract:
    def test_outputs_have_consistent_shapes_and_types(self, road_with_crack):
        result = segment_road_damage(road_with_crack)
        height, width = road_with_crack.shape[:2]
        assert result.overlay.shape == (height, width, 3)
        assert result.crack_mask.shape == (height, width)
        assert result.pothole_mask.shape == (height, width)
        assert result.crack_mask.dtype == np.uint8

    def test_masks_contain_only_zero_and_255(self, road_with_pothole):
        result = segment_road_damage(road_with_pothole)
        assert set(np.unique(result.pothole_mask)) <= {0, 255}

    def test_percentages_stay_within_0_and_100(self, road_with_pothole):
        result = segment_road_damage(road_with_pothole)
        assert 0 <= result.crack_percent <= 100
        assert 0 <= result.pothole_percent <= 100

    def test_input_image_is_not_modified(self, road_with_pothole):
        before = road_with_pothole.copy()
        segment_road_damage(road_with_pothole)
        assert np.array_equal(before, road_with_pothole)

    def test_same_input_gives_same_output(self, road_with_crack):
        first = segment_road_damage(road_with_crack)
        second = segment_road_damage(road_with_crack)
        assert first.crack_percent == second.crack_percent
        assert np.array_equal(first.overlay, second.overlay)

    def test_oversized_image_is_downscaled(self):
        big = np.full((2400, 3200, 3), 140, dtype=np.uint8)
        assert max(segment_road_damage(big).overlay.shape[:2]) == 800

    def test_tiny_image_does_not_crash(self):
        tiny = np.full((3, 3, 3), 140, dtype=np.uint8)
        assert segment_road_damage(tiny).crack_percent == 0
