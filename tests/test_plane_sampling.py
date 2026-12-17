"""Tests for the plane sampling utility module."""

import numpy as np
import pytest

from brainglobe_registration.utils.plane_sampling import (
    build_rotation_matrix,
    compute_rotation_offset,
    sample_annotation_plane,
    sample_plane,
    sample_plane_blockwise,
)


class TestBuildRotationMatrix:
    """Tests for build_rotation_matrix()."""

    def test_identity_rotation(self):
        """Zero angles should produce identity matrix."""
        result = build_rotation_matrix(0, 0, 0)
        np.testing.assert_array_almost_equal(result, np.eye(3))

    def test_output_shape(self):
        """Should always return a 3x3 matrix."""
        result = build_rotation_matrix(10, 20, 30)
        assert result.shape == (3, 3)

    def test_orthogonal_matrix(self):
        """Rotation matrices are orthogonal: R @ R.T = I."""
        result = build_rotation_matrix(45, 30, 60)
        product = result @ result.T
        np.testing.assert_array_almost_equal(product, np.eye(3))

    def test_determinant_is_one(self):
        """Rotation matrices have determinant 1 (proper rotation)."""
        result = build_rotation_matrix(10, 20, 30)
        assert np.isclose(np.linalg.det(result), 1.0)

    def test_90_degree_roll(self):
        """90-degree roll around X-axis should swap Y and Z."""
        result = build_rotation_matrix(90, 0, 0)
        # X stays the same, Y->Z, Z->-Y
        expected = np.array(
            [
                [1, 0, 0],
                [0, 0, -1],
                [0, 1, 0],
            ]
        )
        np.testing.assert_array_almost_equal(result, expected)


class TestSamplePlane:
    """Tests for sample_plane()."""

    @pytest.fixture
    def simple_volume(self):
        """Create a simple 3D volume with known values."""
        volume = np.zeros((10, 20, 30), dtype=np.float64)
        # Put a known value at the center slice
        volume[5, :, :] = 1.0
        return volume

    @pytest.fixture
    def gradient_volume(self):
        """Create a volume where each z-slice has a distinct value."""
        volume = np.zeros((10, 20, 30), dtype=np.float64)
        for z in range(10):
            volume[z, :, :] = z
        return volume

    def test_identity_rotation_matches_direct_slice(self, gradient_volume):
        """With identity rotation, sampled plane should match direct slice."""
        z_index = 5
        inv_rotation, offset, _ = compute_rotation_offset(
            0, 0, 0, gradient_volume.shape
        )
        result = sample_plane(
            gradient_volume,
            z_index=float(z_index),
            inv_rotation=inv_rotation,
            offset=offset,
            interpolation_order=0,
        )
        expected = gradient_volume[z_index, :, :]
        np.testing.assert_array_almost_equal(result, expected)

    def test_output_shape_default(self, simple_volume):
        """Default output shape should be (H, W) of the volume."""
        inv_rotation, offset, _ = compute_rotation_offset(
            0, 0, 0, simple_volume.shape
        )
        result = sample_plane(
            simple_volume,
            z_index=5.0,
            inv_rotation=inv_rotation,
            offset=offset,
        )
        assert result.shape == (20, 30)

    def test_output_shape_custom(self, simple_volume):
        """Custom output shape should be respected."""
        inv_rotation, offset, _ = compute_rotation_offset(
            0, 0, 0, simple_volume.shape
        )
        result = sample_plane(
            simple_volume,
            z_index=5.0,
            inv_rotation=inv_rotation,
            offset=offset,
            output_shape=(10, 15),
        )
        assert result.shape == (10, 15)

    def test_out_of_bounds_returns_zero(self, simple_volume):
        """Sampling outside the volume should return zeros."""
        inv_rotation, offset, _ = compute_rotation_offset(
            0, 0, 0, simple_volume.shape
        )
        result = sample_plane(
            simple_volume,
            z_index=100.0,  # Way outside
            inv_rotation=inv_rotation,
            offset=offset,
        )
        np.testing.assert_array_equal(result, np.zeros((20, 30)))

    def test_rotated_plane_not_equal_to_straight(self, gradient_volume):
        """A rotated sample should differ from a straight slice."""
        inv_rotation_id, offset_id, output_shape_id = compute_rotation_offset(
            0, 0, 0, gradient_volume.shape
        )
        straight = sample_plane(
            gradient_volume,
            z_index=5.0,
            inv_rotation=inv_rotation_id,
            offset=offset_id,
        )
        inv_rotation_rot, offset_rot, output_shape_rot = (
            compute_rotation_offset(45, 0, 0, gradient_volume.shape)
        )
        rotated = sample_plane(
            gradient_volume,
            z_index=5.0,
            inv_rotation=inv_rotation_rot,
            offset=offset_rot,
            output_shape=(output_shape_rot[1], output_shape_rot[2]),
        )
        # They should NOT be the same (shapes may differ due to bounding box)
        # Check that the content differs when comparing overlapping region
        assert not np.allclose(
            straight, rotated[: straight.shape[0], : straight.shape[1]]
        )

    def test_interpolation_order_0(self, gradient_volume):
        """Nearest-neighbor interpolation should give integer-like values."""
        inv_rotation, offset, _ = compute_rotation_offset(
            0, 0, 0, gradient_volume.shape
        )
        result = sample_plane(
            gradient_volume,
            z_index=5.0,
            inv_rotation=inv_rotation,
            offset=offset,
            interpolation_order=0,
        )
        # With identity rotation and integer z, all values should be exactly 5
        np.testing.assert_array_equal(result, 5.0)

    def test_mode_nearest_no_zeros_at_edge(self, gradient_volume):
        """With mode='nearest', edge pixels should clamp (not be zero)."""
        inv_rotation, offset, output_shape = compute_rotation_offset(
            15, 0, 0, gradient_volume.shape
        )
        result_nearest = sample_plane(
            gradient_volume,
            z_index=5.0,
            inv_rotation=inv_rotation,
            offset=offset,
            output_shape=(output_shape[1], output_shape[2]),
            interpolation_order=1,
            mode="nearest",
        )
        result_constant = sample_plane(
            gradient_volume,
            z_index=5.0,
            inv_rotation=inv_rotation,
            offset=offset,
            output_shape=(output_shape[1], output_shape[2]),
            interpolation_order=1,
            mode="constant",
            cval=0.0,
        )
        # nearest mode should have no zeros where constant mode does
        # (at least at the borders that go outside the volume)
        constant_zeros = np.sum(result_constant == 0)
        nearest_zeros = np.sum(result_nearest == 0)
        assert nearest_zeros <= constant_zeros

    def test_mode_constant_default(self, simple_volume):
        """Default mode should be 'constant' with cval=0."""
        inv_rotation, offset, _ = compute_rotation_offset(
            0, 0, 0, simple_volume.shape
        )
        result = sample_plane(
            simple_volume,
            z_index=100.0,  # outside volume
            inv_rotation=inv_rotation,
            offset=offset,
        )
        # Should be all zeros with default mode='constant', cval=0
        np.testing.assert_array_equal(result, 0.0)


class TestSampleAnnotationPlane:
    """Tests for sample_annotation_plane()."""

    @pytest.fixture
    def annotation_volume(self):
        """Create a simple annotation volume with integer labels."""
        volume = np.zeros((10, 20, 30), dtype=np.int32)
        volume[5, :10, :15] = 1
        volume[5, 10:, 15:] = 2
        volume[3, :, :] = 3
        return volume

    def test_preserves_integer_labels(self, annotation_volume):
        """Annotation sampling should preserve integer label values."""
        inv_rotation, offset, _ = compute_rotation_offset(
            0, 0, 0, annotation_volume.shape
        )
        result = sample_annotation_plane(
            annotation_volume,
            z_index=5.0,
            inv_rotation=inv_rotation,
            offset=offset,
        )
        unique_values = set(np.unique(result))
        # Should only contain original labels (0, 1, 2)
        assert unique_values.issubset({0, 1, 2})

    def test_preserves_dtype(self, annotation_volume):
        """Output dtype should match input dtype."""
        inv_rotation, offset, _ = compute_rotation_offset(
            0, 0, 0, annotation_volume.shape
        )
        result = sample_annotation_plane(
            annotation_volume,
            z_index=5.0,
            inv_rotation=inv_rotation,
            offset=offset,
        )
        assert result.dtype == annotation_volume.dtype

    def test_identity_matches_direct_slice(self, annotation_volume):
        """With identity rotation, should match direct slice."""
        z_index = 5
        inv_rotation, offset, _ = compute_rotation_offset(
            0, 0, 0, annotation_volume.shape
        )
        result = sample_annotation_plane(
            annotation_volume,
            z_index=float(z_index),
            inv_rotation=inv_rotation,
            offset=offset,
        )
        expected = annotation_volume[z_index, :, :]
        np.testing.assert_array_equal(result, expected)

    def test_no_interpolation_artifacts(self, annotation_volume):
        """Even with rotation, should not produce fractional labels."""
        inv_rotation, offset, output_shape = compute_rotation_offset(
            10, 5, 3, annotation_volume.shape
        )
        result = sample_annotation_plane(
            annotation_volume,
            z_index=5.0,
            inv_rotation=inv_rotation,
            offset=offset,
            output_shape=(output_shape[1], output_shape[2]),
        )
        # All values should be integers (no interpolation artifacts)
        np.testing.assert_array_equal(result, result.astype(int))


@pytest.mark.parametrize(
    "angles", [(0, 0, 0), (10, 5, 3), (30, 10, 5), (0, 45, 0), (-170, 20, 60)]
)
@pytest.mark.parametrize("block_rows", [1, 7, 1000])
def test_sample_plane_blockwise_matches_whole_volume(angles, block_rows):
    """Block-wise cubic sampling matches sampling the whole volume."""
    rng = np.random.default_rng(0)
    volume = rng.integers(0, 1000, (40, 30, 50)).astype(np.uint16)
    inv_rotation, offset, output_shape = compute_rotation_offset(
        *angles, volume.shape
    )
    plane_shape = (output_shape[1], output_shape[2])

    for z_index in [0.0, 13.0, 39.0]:
        expected = sample_plane(
            volume.astype(np.float64),
            z_index,
            inv_rotation,
            offset,
            output_shape=plane_shape,
            interpolation_order=3,
        )
        result = sample_plane_blockwise(
            volume,
            z_index,
            inv_rotation,
            offset,
            output_shape=plane_shape,
            interpolation_order=3,
            block_rows=block_rows,
        )

        assert result.shape == plane_shape
        assert result.dtype == np.float64
        np.testing.assert_allclose(result, expected, atol=1e-2)


def test_sample_plane_blockwise_outside_volume_is_cval():
    """A plane entirely outside the volume is filled with cval."""
    volume = np.ones((10, 10, 10), dtype=np.uint16)
    inv_rotation, offset, output_shape = compute_rotation_offset(
        0, 0, 0, volume.shape
    )

    result = sample_plane_blockwise(
        volume,
        50.0,
        inv_rotation,
        offset,
        output_shape=(output_shape[1], output_shape[2]),
        cval=-1.0,
    )

    assert np.all(result == -1.0)
