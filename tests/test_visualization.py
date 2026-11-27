import numpy as np
import pytest

from medimageflow import (
    mip_visualization,
    registration_field_visualization,
    visualization,
)

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def close_figures():
    from matplotlib import pyplot as plt

    yield
    plt.close("all")


def test_visualization_displays_2d_rgb_as_one_image() -> None:
    image = np.zeros((8, 12, 3), dtype=np.uint8)
    figure, axes = visualization(image, spatial_dims=2, show=False)

    assert len(axes) == 1
    assert np.asarray(axes[0].images[0].get_array()).shape == image.shape
    figure.clear()


def test_visualization_accepts_figure_name() -> None:
    figure, _ = visualization(
        np.zeros((8, 12)), figure_name="patient-001", show=False
    )

    assert figure.get_label() == "patient-001"
    figure.clear()


def test_visualization_displays_three_central_volume_views() -> None:
    image = np.arange(5 * 7 * 9).reshape(5, 7, 9)
    figure, axes = visualization(image, show=False)

    assert [np.asarray(axis.images[0].get_array()).shape for axis in axes] == [
        (7, 9),
        (5, 9),
        (5, 7),
    ]
    assert np.array_equal(axes[0].images[0].get_array(), image[2])
    figure.clear()


def test_visualization_supports_channels_last_rgb_volume() -> None:
    image = np.zeros((5, 7, 9, 3), dtype=np.uint8)
    figure, axes = visualization(image, show=False)

    assert [np.asarray(axis.images[0].get_array()).shape for axis in axes] == [
        (7, 9, 3),
        (5, 9, 3),
        (5, 7, 3),
    ]
    figure.clear()


def test_visualization_uses_physical_extent() -> None:
    image = np.zeros((5, 7, 9))
    figure, axes = visualization(image, spacing=(2.0, 3.0, 4.0), show=False)

    np.testing.assert_allclose(
        axes[0].images[0].get_extent(), (-2.0, 34.0, 19.5, -1.5)
    )
    np.testing.assert_allclose(
        axes[1].images[0].get_extent(), (-2.0, 34.0, 9.0, -1.0)
    )
    np.testing.assert_allclose(
        axes[2].images[0].get_extent(), (-1.5, 19.5, 9.0, -1.0)
    )
    figure.clear()


@pytest.mark.parametrize("spacing", [(1.0, 2.0), (1.0, 0.0, 2.0)])
def test_visualization_rejects_invalid_spacing(spacing: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        visualization(np.zeros((5, 7, 9)), spacing=spacing, show=False)


def test_mip_visualization_displays_three_maximum_projections() -> None:
    image = np.arange(5 * 7 * 9).reshape(5, 7, 9)
    figure, axes = mip_visualization(image, show=False)

    assert np.array_equal(axes[0].images[0].get_array(), np.max(image, axis=0))
    assert np.array_equal(axes[1].images[0].get_array(), np.max(image, axis=1))
    assert np.array_equal(axes[2].images[0].get_array(), np.max(image, axis=2))
    figure.clear()


def test_mip_visualization_rejects_2d_image() -> None:
    with pytest.raises(ValueError, match="3D volume"):
        mip_visualization(np.zeros((7, 9)), show=False)


def test_mip_visualization_uses_physical_extent() -> None:
    figure, axes = mip_visualization(
        np.zeros((5, 7, 9)), spacing=(2.0, 3.0, 4.0), show=False
    )

    np.testing.assert_allclose(
        axes[0].images[0].get_extent(), (-2.0, 34.0, 19.5, -1.5)
    )
    np.testing.assert_allclose(
        axes[1].images[0].get_extent(), (-2.0, 34.0, 9.0, -1.0)
    )
    np.testing.assert_allclose(
        axes[2].images[0].get_extent(), (-1.5, 19.5, 9.0, -1.0)
    )
    figure.clear()


def test_registration_field_visualization_displays_one_2d_grid() -> None:
    figure, axes = registration_field_visualization(
        np.zeros((2, 20, 30)), grid_shape=(5, 6), show=False
    )

    assert len(axes) == 1
    assert len(axes[0].collections) == 2
    figure.clear()


def test_registration_field_visualization_displays_three_3d_grids() -> None:
    figure, axes = registration_field_visualization(
        np.zeros((3, 10, 20, 30)), grid_shape=(4, 5, 6), show=False
    )

    assert len(axes) == 3
    assert [len(axis.collections) for axis in axes] == [2, 2, 2]
    figure.clear()


def test_registration_field_visualization_uses_custom_slice_indices() -> None:
    field = np.zeros((3, 5, 7, 9))
    field[2, 1, :, :] = 4.0
    figure, axes = registration_field_visualization(
        field, grid_shape=3, slice_indices=(1, 2, 3), show=False
    )

    first_horizontal_line = axes[0].collections[0].get_segments()[0]
    assert first_horizontal_line[0, 0] == pytest.approx(4.0)
    figure.clear()


def test_registration_field_visualization_rejects_invalid_slice_index() -> None:
    with pytest.raises(ValueError, match="out of bounds"):
        registration_field_visualization(
            np.zeros((3, 5, 7, 9)), slice_indices=(5, 2, 3), show=False
        )


@pytest.mark.parametrize("width", [3, 4])
def test_thin_volume_and_color_image_are_distinguishable(width: int) -> None:
    data = np.zeros((6, 7, width))
    with pytest.raises(ValueError, match="ambiguous"):
        visualization(data, show=False)
    for options in ({"spatial_dims": 3}, {"spacing": (1, 2, 3)}):
        _, axes = visualization(data, **options, show=False)
        assert len(axes) == 3
        assert axes[0].images[0].get_array().shape == (7, width)


@pytest.mark.parametrize("display", [visualization, mip_visualization])
def test_plane_titles_follow_ras_affine(display) -> None:
    volume = np.zeros((5, 6, 7))
    _, axes = display(volume, show=False)
    assert all(axis.get_title().startswith("Axis") for axis in axes)
    _, axes = display(volume, affine=np.eye(4), show=False)
    assert [axis.get_title().split()[0] for axis in axes] == ["Sagittal", "Coronal", "Axial"]
    oblique = np.eye(4)
    oblique[:2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    _, axes = display(volume, affine=oblique, show=False)
    assert [axis.get_title().split()[0] for axis in axes] == ["Oblique", "Oblique", "Axial"]


def test_xyz_displacement_points_along_displayed_columns() -> None:
    from medimageflow.metrics import negative_jacobian_percentage_from_displacement

    field = np.zeros((2, 5, 7))
    field[0] = 3
    assert negative_jacobian_percentage_from_displacement(field[None]) == 0
    _, axes = registration_field_visualization(
        field, component_order="xyz", grid_shape=3, show=False,
    )
    np.testing.assert_allclose(axes[0].collections[0].get_segments()[0][0], (3, 0))


def test_named_figure_can_be_redrawn_without_stale_axes() -> None:
    visualization(np.zeros((8, 8)), figure_name="reuse", show=False)
    figure, axes = visualization(np.zeros((5, 6, 7)), figure_name="reuse", show=False)
    assert figure.axes == list(axes)
