import numpy as np
import pytest

from kazus8.features import EPS, FEATURES, extract, gabor_responses, preprocessing, transform


def test_constant_tile():
    raw = np.full((64, 64, 3), 127, dtype="uint8")
    rgb, maps, _ = extract(raw)
    np.testing.assert_allclose(rgb, 127 / 255)
    for name in ("exg", "sobel", "local_std", "saturation", "green_red", "entropy"):
        np.testing.assert_allclose(maps[name], 0, atol=1e-6)


def test_step_edge_is_local_with_reflected_border():
    raw = np.zeros((64, 64, 3), dtype="uint8")
    raw[:, 32:] = 255
    _, maps, _ = extract(raw, ("sobel", "local_std", "entropy"))
    np.testing.assert_allclose(maps["sobel"][:, 31:33], 4)
    assert np.count_nonzero(maps["sobel"]) == 128
    assert maps["local_std"][:, 31:33].min() > 0.4
    expected = -0.4 * np.log2(0.4) - 0.6 * np.log2(0.6)
    np.testing.assert_allclose(maps["entropy"][:, 31:33], expected, atol=1e-6)
    assert not maps["entropy"][:, :30].any()


@pytest.mark.parametrize(("axis", "orientation"), [(0, 0), (1, 2)])
def test_gabor_detects_directional_stripes(axis, orientation):
    stripes = (1 + np.cos(2 * np.pi * np.arange(64) / 8)) / 2
    gray = np.tile(stripes, (64, 1)).astype("float32")
    if axis:
        gray = gray.T.copy()
    response = gabor_responses(gray)[1, :, 16:-16, 16:-16].mean(axis=(1, 2))
    assert np.argmax(response) == orientation
    assert response.max() > 2 * np.median(response)


def test_shapes_finite_and_channel_order():
    raw = np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype="uint8")
    rgb, maps, directions = extract(raw, orientation=True)
    assert rgb.dtype == np.float32
    assert directions.shape == (2, 4, 64, 64)
    assert np.isfinite(directions).all()
    for item in maps.values():
        assert item.shape == (64, 64)
        assert np.isfinite(item).all()
    stats = {name: {"mean": 0.125, "std": 0.5} for name in FEATURES}
    config = preprocessing(FEATURES, stats, ("N", "A", "U"))
    result = transform(raw, config)
    assert result.dtype == np.float32
    assert result.shape == (64, 64, 10)
    np.testing.assert_array_equal(result[..., :3], rgb)
    for channel, name in enumerate(FEATURES, start=3):
        np.testing.assert_allclose(result[..., channel], (maps[name] - 0.125) / 0.5)


def test_vegetation_formulas_and_black_denominator():
    raw = np.zeros((64, 64, 3), dtype="uint8")
    raw[:, 32:, 1] = 255
    _, maps, _ = extract(raw, ("exg", "saturation", "green_red"))
    for name in maps:
        np.testing.assert_array_equal(maps[name][:, :32], 0)
    np.testing.assert_equal(maps["exg"][:, 32:], 2)
    for name in ("saturation", "green_red"):
        np.testing.assert_allclose(maps[name][:, 32:], 1 / (1 + EPS))
