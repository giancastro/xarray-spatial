"""Test coverage sweep additions for pathfinding (2026-05-21).

Closes gaps identified by /sweep-test-coverage against
``xrspatial/pathfinding.py``:

- Cat 2 (NaN / Inf): +Inf and -Inf surface cells, +Inf friction cells,
  all-NaN surface, all-zero friction.
- Cat 3 (geometric): 1x1, 1xN, Nx1 rasters across the four backends
  (cupy / dask+cupy are static-guarded; CUDA was unavailable on the
  host that wrote these tests).  Non-square cellsize sanity check.
- Cat 4 (parameters): invalid ``connectivity``, surface dim mismatch,
  start/goal outside graph, friction shape mismatch, multiple-value
  barrier lists, ``_held_karp`` n=2 branch, ``multi_stop_search``
  malformed waypoints, ``optimize_order`` with <3 waypoints, HPA*
  trigger via the public a_star_search entry point.

These tests do not modify ``xrspatial/pathfinding.py``.  They pin the
current behaviour so future regressions surface as a test failure.
"""

from __future__ import annotations

import warnings
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

try:
    import dask.array as da
except ImportError:  # pragma: no cover - exercised on minimal installs
    da = None

from xrspatial import a_star_search, multi_stop_search
from xrspatial.pathfinding import (
    _held_karp,
    _nearest_neighbor_2opt,
    _MAX_WAYPOINTS,
)
from xrspatial.tests.general_checks import (
    cuda_and_cupy_available,
    dask_array_available,
)
from xrspatial.utils import has_cuda_and_cupy, has_dask_array


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_simple_raster(data, cellsize_x=1.0, cellsize_y=1.0,
                       dims=('y', 'x'), attrs_extra=None):
    """Build a 2-D DataArray with explicit cellsize-matched coords.

    ``attrs['res']`` is set to ``(cellsize_x, cellsize_y)`` so that
    ``get_dataarray_resolution`` reads the expected values.  Coords are
    set so that y descends and x ascends, matching the convention used
    throughout the existing pathfinding tests.
    """
    h, w = data.shape
    attrs = {'res': (cellsize_x, cellsize_y)}
    if attrs_extra is not None:
        attrs.update(attrs_extra)
    raster = xr.DataArray(data.astype(np.float64), dims=list(dims),
                          attrs=attrs)
    if h == 1:
        raster[dims[0]] = np.array([0.0])
    else:
        raster[dims[0]] = np.linspace((h - 1) * cellsize_y, 0.0, h)
    if w == 1:
        raster[dims[1]] = np.array([0.0])
    else:
        raster[dims[1]] = np.linspace(0.0, (w - 1) * cellsize_x, w)
    return raster


def _to_backend(raster, backend, chunks=(3, 3)):
    """Convert an eager numpy DataArray to the requested backend."""
    if backend == 'numpy':
        return raster
    if backend == 'dask+numpy':
        out = raster.copy()
        out.data = da.from_array(out.data, chunks=chunks)
        return out
    if backend == 'cupy':
        import cupy
        out = raster.copy()
        out.data = cupy.asarray(out.data)
        return out
    if backend == 'dask+cupy':
        import cupy
        out = raster.copy()
        out.data = da.from_array(cupy.asarray(out.data), chunks=chunks)
        return out
    raise ValueError(f"unknown backend {backend!r}")


def _values_as_numpy(result):
    """Pull a numpy view of a result that may be cupy / dask / dask+cupy."""
    data = result.data
    if has_dask_array() and isinstance(data, da.Array):
        data = data.compute()
    if hasattr(data, 'get'):
        data = data.get()
    return np.asarray(data)


_eager_backends = ['numpy']
if has_dask_array():
    _eager_backends.append('dask+numpy')


# ===========================================================================
# Cat 3 (geometric edge cases) -- degenerate raster shapes
# ===========================================================================

class TestDegenerateShapes:
    """1x1 / 1xN / Nx1 inputs across numpy + dask backends.

    The numba A* kernel allocates parent/g-cost arrays sized from
    ``data.shape``; a regression that lost the 1-pixel guards would
    silently divide by zero in the neighbourhood walk or return
    incorrect costs.  GPU paths are exercised by parity-style tests that
    are skipped automatically when CUDA is unavailable.
    """

    # --- 1x1 single pixel ---
    @pytest.mark.parametrize("backend", _eager_backends)
    def test_1x1_start_equals_goal(self, backend):
        raster = _make_simple_raster(np.ones((1, 1)))
        raster = _to_backend(raster, backend, chunks=(1, 1))
        res = a_star_search(raster, (0.0, 0.0), (0.0, 0.0))
        vals = _values_as_numpy(res)
        assert vals.shape == (1, 1)
        assert vals[0, 0] == 0.0

    @cuda_and_cupy_available
    def test_1x1_start_equals_goal_cupy(self):
        raster = _make_simple_raster(np.ones((1, 1)))
        raster = _to_backend(raster, 'cupy')
        res = a_star_search(raster, (0.0, 0.0), (0.0, 0.0))
        vals = _values_as_numpy(res)
        assert vals.shape == (1, 1)
        assert vals[0, 0] == 0.0

    @cuda_and_cupy_available
    @pytest.mark.skipif(not has_dask_array(), reason="Requires dask.Array")
    def test_1x1_start_equals_goal_dask_cupy(self):
        raster = _make_simple_raster(np.ones((1, 1)))
        raster = _to_backend(raster, 'dask+cupy', chunks=(1, 1))
        res = a_star_search(raster, (0.0, 0.0), (0.0, 0.0))
        vals = _values_as_numpy(res)
        assert vals.shape == (1, 1)
        assert vals[0, 0] == 0.0

    # --- 1xN single row ---
    @pytest.mark.parametrize("backend", _eager_backends)
    def test_1xN_strip_path(self, backend):
        raster = _make_simple_raster(np.ones((1, 5)))
        raster = _to_backend(raster, backend, chunks=(1, 3))
        # 1 row -> 4-connectivity is enough; let A* pick 8-conn anyway
        res = a_star_search(raster, (0.0, 0.0), (0.0, 4.0))
        vals = _values_as_numpy(res)
        assert vals.shape == (1, 5)
        # Linear path along the row: costs 0, 1, 2, 3, 4
        np.testing.assert_allclose(vals.ravel(), [0.0, 1.0, 2.0, 3.0, 4.0])

    @pytest.mark.parametrize("backend", _eager_backends)
    def test_1xN_strip_4_conn(self, backend):
        raster = _make_simple_raster(np.ones((1, 5)))
        raster = _to_backend(raster, backend, chunks=(1, 3))
        res = a_star_search(raster, (0.0, 0.0), (0.0, 4.0),
                            connectivity=4)
        vals = _values_as_numpy(res)
        np.testing.assert_allclose(vals.ravel(), [0.0, 1.0, 2.0, 3.0, 4.0])

    # --- Nx1 single column ---
    @pytest.mark.parametrize("backend", _eager_backends)
    def test_Nx1_strip_path(self, backend):
        raster = _make_simple_raster(np.ones((5, 1)))
        raster = _to_backend(raster, backend, chunks=(3, 1))
        # y descends 4..0, x is just [0]
        res = a_star_search(raster, (4.0, 0.0), (0.0, 0.0))
        vals = _values_as_numpy(res).ravel()
        assert vals.shape == (5,)
        np.testing.assert_allclose(vals, [0.0, 1.0, 2.0, 3.0, 4.0])

    @cuda_and_cupy_available
    def test_1xN_strip_path_cupy(self):
        raster = _make_simple_raster(np.ones((1, 5)))
        raster = _to_backend(raster, 'cupy')
        res = a_star_search(raster, (0.0, 0.0), (0.0, 4.0))
        vals = _values_as_numpy(res)
        np.testing.assert_allclose(vals.ravel(), [0.0, 1.0, 2.0, 3.0, 4.0])

    @cuda_and_cupy_available
    def test_Nx1_strip_path_cupy(self):
        raster = _make_simple_raster(np.ones((5, 1)))
        raster = _to_backend(raster, 'cupy')
        res = a_star_search(raster, (4.0, 0.0), (0.0, 0.0))
        vals = _values_as_numpy(res).ravel()
        np.testing.assert_allclose(vals, [0.0, 1.0, 2.0, 3.0, 4.0])

    @cuda_and_cupy_available
    @pytest.mark.skipif(not has_dask_array(), reason="Requires dask.Array")
    def test_1xN_strip_path_dask_cupy(self):
        raster = _make_simple_raster(np.ones((1, 5)))
        raster = _to_backend(raster, 'dask+cupy', chunks=(1, 3))
        res = a_star_search(raster, (0.0, 0.0), (0.0, 4.0))
        vals = _values_as_numpy(res)
        np.testing.assert_allclose(vals.ravel(), [0.0, 1.0, 2.0, 3.0, 4.0])

    @cuda_and_cupy_available
    @pytest.mark.skipif(not has_dask_array(), reason="Requires dask.Array")
    def test_Nx1_strip_path_dask_cupy(self):
        raster = _make_simple_raster(np.ones((5, 1)))
        raster = _to_backend(raster, 'dask+cupy', chunks=(3, 1))
        res = a_star_search(raster, (4.0, 0.0), (0.0, 0.0))
        vals = _values_as_numpy(res).ravel()
        np.testing.assert_allclose(vals, [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_non_square_cellsize_diagonal(self):
        """Diagonal cost must use sqrt(cellsize_x**2 + cellsize_y**2)."""
        raster = _make_simple_raster(np.ones((5, 5)),
                                     cellsize_x=1.0, cellsize_y=2.0)
        res = a_star_search(raster, (8.0, 0.0), (0.0, 4.0))
        vals = res.values
        # Pure 8-connected diagonal across the grid: 4 steps of sqrt(1+4)
        expected = 4 * np.sqrt(5.0)
        np.testing.assert_allclose(vals[4, 4], expected, rtol=1e-10)


# ===========================================================================
# Cat 2 (NaN / Inf / nodata edge cases)
# ===========================================================================

class TestNaNAndInfEdgeCases:
    """All-NaN inputs, +/-Inf surface and friction values."""

    def test_all_nan_surface_warns_and_returns_nan(self):
        raster = _make_simple_raster(np.full((5, 5), np.nan))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            res = a_star_search(raster, (4.0, 0.0), (0.0, 4.0))
        messages = [str(w.message) for w in caught]
        assert any("non crossable" in m for m in messages)
        assert np.all(np.isnan(res.values))

    @pytest.mark.skipif(not has_dask_array(), reason="Requires dask.Array")
    def test_all_nan_surface_dask(self):
        raster = _make_simple_raster(np.full((5, 5), np.nan))
        raster = _to_backend(raster, 'dask+numpy', chunks=(3, 3))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            res = a_star_search(raster, (4.0, 0.0), (0.0, 4.0))
        assert isinstance(res.data, da.Array)
        assert np.all(np.isnan(_values_as_numpy(res)))

    @pytest.mark.parametrize("inf_value", [np.inf, -np.inf])
    @pytest.mark.parametrize("backend", _eager_backends)
    def test_inf_surface_is_traversable(self, backend, inf_value):
        """+/-Inf surface cells are not barriers (only NaN cells are).

        ``_is_not_crossable`` checks ``np.isnan`` plus the explicit
        ``barriers`` list -- it does **not** treat Inf as a barrier.
        This pin documents the contract.
        """
        data = np.ones((3, 5))
        data[1, 2] = inf_value  # Inf cell in the middle row
        raster = _make_simple_raster(data)
        raster = _to_backend(raster, backend, chunks=(3, 3))
        # Direct path across the middle row, which goes through Inf cell
        res = a_star_search(raster, (1.0, 0.0), (1.0, 4.0),
                            connectivity=4)
        vals = _values_as_numpy(res)
        # Inf cell is visited; cost at that cell equals the cumulative
        # geometric distance from start (kernel does not multiply by the
        # surface value when no friction is supplied).
        assert np.isfinite(vals[1, 2])
        assert np.isfinite(vals[1, 4])

    def test_inf_friction_cell_is_impassable(self):
        """+Inf friction cell forces a detour (impassable via the
        ``np.isfinite(f_v_val)`` guard in ``_a_star_search``)."""
        data = np.ones((3, 5))
        friction = np.ones((3, 5))
        friction[0, 2] = np.inf
        surface = _make_simple_raster(data)
        friction_r = _make_simple_raster(friction)
        res = a_star_search(surface, (2.0, 0.0), (2.0, 4.0),
                            friction=friction_r)
        vals = res.values
        # The +Inf friction cell must not be on the path
        assert np.isnan(vals[0, 2])
        # But a path must still exist around it
        assert np.isfinite(vals[0, 4])

    def test_negative_friction_is_impassable(self):
        """A single negative friction cell forces a detour, mirroring
        the all-zero ValueError semantics at the cell level."""
        data = np.ones((3, 5))
        friction = np.ones((3, 5))
        friction[0, 2] = -1.0
        surface = _make_simple_raster(data)
        friction_r = _make_simple_raster(friction)
        res = a_star_search(surface, (2.0, 0.0), (2.0, 4.0),
                            friction=friction_r)
        vals = res.values
        assert np.isnan(vals[0, 2])
        assert np.isfinite(vals[0, 4])

    def test_all_zero_friction_raises(self):
        surface = _make_simple_raster(np.ones((3, 5)))
        friction = _make_simple_raster(np.zeros((3, 5)))
        with pytest.raises(ValueError, match="no positive finite values"):
            a_star_search(surface, (2.0, 0.0), (2.0, 4.0),
                          friction=friction)

    def test_all_nan_friction_raises(self):
        surface = _make_simple_raster(np.ones((3, 5)))
        friction = _make_simple_raster(np.full((3, 5), np.nan))
        with pytest.raises(ValueError, match="no positive finite values"):
            a_star_search(surface, (2.0, 0.0), (2.0, 4.0),
                          friction=friction)

    def test_all_inf_friction_raises(self):
        surface = _make_simple_raster(np.ones((3, 5)))
        friction = _make_simple_raster(np.full((3, 5), np.inf))
        with pytest.raises(ValueError, match="no positive finite values"):
            a_star_search(surface, (2.0, 0.0), (2.0, 4.0),
                          friction=friction)

    @pytest.mark.skipif(not has_dask_array(), reason="Requires dask.Array")
    def test_all_zero_friction_raises_dask(self):
        surface = _make_simple_raster(np.ones((4, 4)))
        surface = _to_backend(surface, 'dask+numpy', chunks=(2, 2))
        friction = _make_simple_raster(np.zeros((4, 4)))
        friction = _to_backend(friction, 'dask+numpy', chunks=(2, 2))
        with pytest.raises(ValueError, match="no positive finite values"):
            a_star_search(surface, (3.0, 0.0), (0.0, 3.0),
                          friction=friction)

    @pytest.mark.skipif(not has_dask_array(), reason="Requires dask.Array")
    def test_inf_friction_blocks_dask_path(self):
        """Inf friction blocks passage on the sparse dask A* loop too."""
        data = np.ones((3, 5))
        friction = np.ones((3, 5))
        friction[0, 2] = np.inf
        surface = _make_simple_raster(data)
        surface = _to_backend(surface, 'dask+numpy', chunks=(3, 3))
        friction_r = _make_simple_raster(friction)
        friction_r = _to_backend(friction_r, 'dask+numpy', chunks=(3, 3))
        res = a_star_search(surface, (2.0, 0.0), (2.0, 4.0),
                            friction=friction_r)
        vals = _values_as_numpy(res)
        assert np.isnan(vals[0, 2])
        assert np.isfinite(vals[0, 4])


# ===========================================================================
# Cat 4 (parameter coverage)
# ===========================================================================

class TestParameterValidation:
    """Public-API validation paths in ``a_star_search``."""

    def test_invalid_connectivity_raises(self):
        raster = _make_simple_raster(np.ones((3, 3)))
        with pytest.raises(ValueError, match="4 or 8-connectivity"):
            a_star_search(raster, (2.0, 0.0), (0.0, 2.0),
                          connectivity=3)

    def test_invalid_connectivity_zero_raises(self):
        raster = _make_simple_raster(np.ones((3, 3)))
        with pytest.raises(ValueError, match="4 or 8-connectivity"):
            a_star_search(raster, (2.0, 0.0), (0.0, 2.0),
                          connectivity=0)

    def test_dim_name_mismatch_raises(self):
        """``surface.dims != (y, x)`` raises ValueError."""
        raster = _make_simple_raster(np.ones((3, 3)),
                                     dims=('lat', 'lon'))
        # Default x='x', y='y' -- but dims are ('lat','lon')
        with pytest.raises(ValueError,
                           match=r"`surface.coords` should be named"):
            a_star_search(raster, (0.0, 0.0), (2.0, 2.0))

    def test_dim_kwargs_let_lat_lon_through(self):
        """Passing explicit x='lon', y='lat' makes the dim check pass."""
        raster = _make_simple_raster(np.ones((3, 3)),
                                     dims=('lat', 'lon'))
        res = a_star_search(raster, (2.0, 0.0), (0.0, 2.0),
                            x='lon', y='lat')
        assert res.dims == ('lat', 'lon')

    def test_start_outside_surface_raises(self):
        raster = _make_simple_raster(np.ones((3, 3)))
        with pytest.raises(ValueError,
                           match="start location outside the surface"):
            a_star_search(raster, (1000.0, 1000.0), (0.0, 0.0))

    def test_goal_outside_surface_raises(self):
        raster = _make_simple_raster(np.ones((3, 3)))
        with pytest.raises(ValueError,
                           match="goal location outside the surface"):
            a_star_search(raster, (0.0, 0.0), (1000.0, 1000.0))

    def test_friction_shape_mismatch_raises(self):
        surface = _make_simple_raster(np.ones((3, 5)))
        friction = _make_simple_raster(np.ones((2, 4)))
        with pytest.raises(ValueError, match="same shape as surface"):
            a_star_search(surface, (2.0, 0.0), (2.0, 4.0),
                          friction=friction)

    def test_multiple_barrier_values(self):
        """``barriers=[1, 2]`` must block both values simultaneously."""
        data = np.array([
            [0, 1, 2, 0, 0],
            [0, 1, 2, 0, 0],
            [0, 0, 2, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ], dtype=np.float64)
        raster = _make_simple_raster(data)
        res = a_star_search(raster, (4.0, 0.0), (4.0, 4.0),
                            barriers=[1, 2])
        vals = res.values
        # Cells with value 1 or 2 must not be on the path
        assert np.all(np.isnan(vals[(data == 1)]))
        assert np.all(np.isnan(vals[(data == 2)]))
        # Goal must still be reachable via the unblocked rows
        assert np.isfinite(vals[0, 4])

    @pytest.mark.skipif(not has_dask_array(), reason="Requires dask.Array")
    def test_multiple_barrier_values_dask(self):
        data = np.array([
            [0, 1, 2, 0, 0],
            [0, 1, 2, 0, 0],
            [0, 0, 2, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ], dtype=np.float64)
        raster = _make_simple_raster(data)
        raster = _to_backend(raster, 'dask+numpy', chunks=(3, 3))
        res = a_star_search(raster, (4.0, 0.0), (4.0, 4.0),
                            barriers=[1, 2])
        vals = _values_as_numpy(res)
        assert np.all(np.isnan(vals[(data == 1)]))
        assert np.all(np.isnan(vals[(data == 2)]))
        assert np.isfinite(vals[0, 4])


class TestHPAStarTriggerThroughPublicAPI:
    """Verify the manhattan>1000 + auto-radius branch in
    ``a_star_search`` actually dispatches to ``_hpa_star_search``.

    Existing tests call ``_hpa_star_search`` directly; this one pins
    the dispatch surface so a refactor that breaks the trigger
    condition fails CI.
    """

    def test_hpa_dispatch_via_auto_radius(self):
        # 1100x1100 grid, manhattan from (0,0) to (1099,1099) = 2198 > 1000.
        # Mock memory so the full grid (1100*1100*65 ~ 78MB) exceeds 50%
        # of available memory and triggers auto-radius selection.
        data = np.ones((1100, 1100))
        raster = _make_simple_raster(data)
        with patch('xrspatial.pathfinding._hpa_star_search') as mock_hpa, \
             patch('xrspatial.pathfinding._available_memory_bytes',
                   return_value=100_000_000):
            mock_hpa.return_value = np.full((1100, 1100), 1.0,
                                            dtype=np.float64)
            a_star_search(raster, (1099.0, 0.0), (0.0, 1099.0))
            assert mock_hpa.called

    def test_hpa_e2e_real_path(self):
        """End-to-end HPA* through the public API on a smaller grid.

        Uses search_radius=None with mocked memory to force auto-radius
        + HPA*; a 1100x1100 grid finishes in <2s for an unblocked path
        and proves the kernel returns a usable result.
        """
        data = np.ones((1100, 1100))
        raster = _make_simple_raster(data)
        with patch('xrspatial.pathfinding._available_memory_bytes',
                   return_value=100_000_000):
            res = a_star_search(raster, (1099.0, 0.0), (0.0, 1099.0))
        vals = res.values
        assert vals.shape == (1100, 1100)
        # Start cost = 0, goal must be reached with a positive cost
        assert vals[0, 0] == 0.0
        assert np.isfinite(vals[1099, 1099])
        assert vals[1099, 1099] > 0


# ===========================================================================
# Multi-stop / TSP coverage
# ===========================================================================

class TestMultiStopValidation:

    def test_waypoint_wrong_length_raises(self):
        raster = _make_simple_raster(np.ones((5, 5)))
        with pytest.raises(ValueError,
                           match="must have exactly 2 elements"):
            multi_stop_search(raster, [(4.0, 0.0), (1.0, 2.0, 3.0)])

    def test_waypoint_wrong_length_first_raises(self):
        raster = _make_simple_raster(np.ones((5, 5)))
        with pytest.raises(ValueError,
                           match="must have exactly 2 elements"):
            multi_stop_search(raster, [(1.0,), (4.0, 0.0)])

    def test_friction_shape_mismatch_raises(self):
        raster = _make_simple_raster(np.ones((5, 5)))
        bad_fric = _make_simple_raster(np.ones((3, 3)))
        with pytest.raises(ValueError, match="same shape as surface"):
            multi_stop_search(raster, [(4.0, 0.0), (0.0, 4.0)],
                              friction=bad_fric)

    def test_optimize_order_with_two_waypoints_warns(self):
        """``optimize_order=True`` with only two waypoints is a no-op
        and emits a UserWarning."""
        raster = _make_simple_raster(np.ones((5, 5)))
        with pytest.warns(UserWarning,
                          match="optimize_order has no effect"):
            multi_stop_search(raster, [(4.0, 0.0), (0.0, 4.0)],
                              optimize_order=True)


class TestTSPSolversEdgeCases:
    """Direct unit coverage for ``_held_karp`` / ``_nearest_neighbor_2opt``
    corner branches that the existing tests do not exercise."""

    def test_held_karp_n_equals_2(self):
        """``n == 2`` is a special early-return branch
        (pathfinding.py:1185)."""
        dist = [[0, 7], [7, 0]]
        order, cost = _held_karp(dist, 0, 1)
        assert order == [0, 1]
        assert cost == 7

    def test_held_karp_asymmetric_n_equals_2(self):
        dist = [[0, 3], [99, 0]]
        order, cost = _held_karp(dist, 0, 1)
        assert order == [0, 1]
        assert cost == 3

    def test_nearest_neighbor_2opt_n_equals_2(self):
        dist = [[0, 7], [7, 0]]
        order, cost = _nearest_neighbor_2opt(dist, 0, 1)
        assert order == [0, 1]
        assert cost == 7

    def test_held_karp_three_waypoints(self):
        """n==3 hits the standard Held-Karp path with a single mid city
        (``nm == 1``); cost = dist[start][mid] + dist[mid][end]."""
        dist = [
            [0, 4, 99],
            [4, 0, 1],
            [99, 1, 0],
        ]
        order, cost = _held_karp(dist, 0, 2)
        assert order == [0, 1, 2]
        assert cost == 5


# ===========================================================================
# Cat 1 (Backend coverage) — dask A* extras
# ===========================================================================

class TestDaskAStarExtras:
    """Additional coverage for the sparse dask A* path."""

    @pytest.mark.skipif(not has_dask_array(), reason="Requires dask.Array")
    def test_dask_path_lru_eviction(self):
        """A 12x12 grid with 3x3 chunks forces many chunk loads; the LRU
        cache (``_ChunkCache`` maxsize=128) must not corrupt path
        reconstruction even when chunks are accessed repeatedly.
        """
        data = np.ones((12, 12))
        agg_np = _make_simple_raster(data)
        agg_dask = _to_backend(agg_np, 'dask+numpy', chunks=(3, 3))
        # zig-zag start/goal so the A* visits multiple chunks
        start = (11.0, 0.0)
        goal = (0.0, 11.0)
        path_np = a_star_search(agg_np, start, goal)
        path_dask = a_star_search(agg_dask, start, goal)
        np.testing.assert_allclose(
            _values_as_numpy(path_dask),
            path_np.values,
            equal_nan=True, atol=1e-10,
        )

    @pytest.mark.skipif(not has_dask_array(), reason="Requires dask.Array")
    def test_dask_friction_rechunk_path(self):
        """When friction.data is a dask Array with different chunks than
        the surface, pathfinding.py:1014 rechunks it to match."""
        data = np.ones((6, 6))
        friction_data = np.ones((6, 6))
        friction_data[2, 2] = 5.0
        surface = _to_backend(_make_simple_raster(data),
                              'dask+numpy', chunks=(3, 3))
        # Friction with mismatched chunks (2, 2)
        friction = _to_backend(_make_simple_raster(friction_data),
                               'dask+numpy', chunks=(2, 2))
        res = a_star_search(surface, (5.0, 0.0), (0.0, 5.0),
                            friction=friction)
        vals = _values_as_numpy(res)
        assert np.isfinite(vals[5, 5])

    @pytest.mark.skipif(not has_dask_array(), reason="Requires dask.Array")
    def test_dask_friction_from_numpy_array(self):
        """When friction is an xr.DataArray backed by numpy but surface
        is dask, pathfinding.py:1017 wraps it via ``da.from_array``."""
        data = np.ones((6, 6))
        friction_data = np.ones((6, 6))
        friction_data[2, 2] = 5.0
        surface = _to_backend(_make_simple_raster(data),
                              'dask+numpy', chunks=(3, 3))
        friction = _make_simple_raster(friction_data)  # numpy-backed
        res = a_star_search(surface, (5.0, 0.0), (0.0, 5.0),
                            friction=friction)
        vals = _values_as_numpy(res)
        assert np.isfinite(vals[5, 5])
