"""
Tests for the multiplicative demand scale of the NYC diversion extrapolation.

``ExtrapolatedDiversionPreprocessor.demand_scale`` multiplies the whole
regression-structured extrapolated series (predictions and residual draws alike)
BEFORE the monthly-mean cap is enforced (scale, then cap). The ensemble class
takes a per-realization ``demand_scales`` dict, records the applied scale as a
``demand_scale`` dataset in each realization's HDF5 group, and refuses any
realization whose date axis intersects the observed diversion window (the
base-class ``process()`` pastes observed diversions over those dates).

Every test runs on a tiny synthetic NYC inflow series (two years, 1946-1947,
entirely outside the Dec 1999 - Nov 2021 observed window); the observed training
data is read once per module and shared, so the whole file runs in well under a
minute.
"""
import h5py
import numpy as np
import pandas as pd
import pytest

import pywrdrb
from pywrdrb.pre.extrapolate_nyc_nj_diversions import (
    ExtrapolatedDiversionEnsemblePreprocessor,
    ExtrapolatedDiversionPreprocessor,
)
from pywrdrb.pywr_drb_node_data import immediate_downstream_nodes_dict, nyc_reservoirs

NYC_CAP_MGD = 800.0
UNCAPPED = 1.0e9
NYC_COLUMNS = ["pepacton", "cannonsville", "neversink", "aggregate"]
SYNTHETIC_START, SYNTHETIC_END = "1946-01-01", "1947-12-31"


def _synthetic_nyc_inflow(start: str, end: str, seed: int = 7) -> pd.Series:
    """A low, seasonal NYC inflow (MGD) so a 1.5x demand pushes some months past 800."""
    dates = pd.date_range(start, end, freq="D")
    rng = np.random.default_rng(seed)
    doy = dates.dayofyear.to_numpy()
    base = 1500.0 + 900.0 * np.cos(2 * np.pi * (doy - 100) / 365.25)
    noise = np.exp(rng.normal(0.0, 0.3, len(dates)))
    return pd.Series(base * noise, index=dates, name="NYC_inflow")


@pytest.fixture(scope="module")
def training_data():
    """The observed NYC diversions and the reconstruction training flows, read once."""
    p = ExtrapolatedDiversionPreprocessor(loc="nyc", max_mean_demand=UNCAPPED)
    p.load()
    return p.training_flow, p.diversion


def _base_preprocessor(training_data, *, demand_scale: float, max_mean_demand: float,
                       start: str = SYNTHETIC_START, end: str = SYNTHETIC_END):
    """A base-class preprocessor on the shared training data and a synthetic inflow."""
    training_flow, diversion = training_data
    p = ExtrapolatedDiversionPreprocessor(
        loc="nyc", max_mean_demand=max_mean_demand, demand_scale=demand_scale,
    )
    p.training_flow = training_flow.copy()
    p.diversion = diversion.copy()
    p.extrapolation_flow = _synthetic_nyc_inflow(start, end).to_frame()
    return p


def _run(p: ExtrapolatedDiversionPreprocessor) -> pd.DataFrame:
    """Process with identical residual draws across calls."""
    np.random.seed(123)
    p.process()
    return p.processed_data


def _monthly_cap_factor(aggregate: pd.Series, cap: float) -> pd.Series:
    """Per-day factor min(1, cap / monthly mean) of the month each day belongs to."""
    monthly_mean = aggregate.groupby([aggregate.index.year, aggregate.index.month]).transform("mean")
    return np.minimum(1.0, cap / monthly_mean)


# ---------------------------------------------------------------------------
# Base class: scale, then cap
# ---------------------------------------------------------------------------

def test_demand_scale_multiplies_the_uncapped_series(training_data):
    unscaled = _run(_base_preprocessor(training_data, demand_scale=1.0, max_mean_demand=UNCAPPED))
    scaled = _run(_base_preprocessor(training_data, demand_scale=1.5, max_mean_demand=UNCAPPED))

    assert len(unscaled) == len(scaled) > 0
    assert (unscaled.index == scaled.index).all()
    assert unscaled.index.min() >= pd.Timestamp(SYNTHETIC_START)
    assert unscaled.index.max() <= pd.Timestamp(SYNTHETIC_END)
    for col in NYC_COLUMNS:
        assert np.allclose(scaled[col].to_numpy(dtype=float),
                           1.5 * unscaled[col].to_numpy(dtype=float), equal_nan=True), col
    # The aggregate is the extrapolated series: finite and non-negative (the
    # nearest-neighbour daily patterns can carry zero-diversion days).
    assert np.isfinite(scaled["aggregate"]).all()
    assert (scaled["aggregate"] >= 0).all()
    assert scaled["aggregate"].mean() > 0


def test_cap_is_enforced_after_scaling(training_data):
    uncapped = _run(_base_preprocessor(training_data, demand_scale=1.5, max_mean_demand=UNCAPPED))
    capped = _run(_base_preprocessor(training_data, demand_scale=1.5, max_mean_demand=None))

    agg_uncapped = uncapped["aggregate"].astype(float)
    agg_capped = capped["aggregate"].astype(float)
    monthly = agg_capped.resample("ME").mean()
    assert (monthly <= NYC_CAP_MGD + 1e-9).all()

    # Some month of the scaled series must actually have been pulled down to the cap:
    # otherwise the test does not exercise scale-then-cap at all.
    assert (agg_uncapped.resample("ME").mean() > NYC_CAP_MGD).any()

    expected = agg_uncapped * _monthly_cap_factor(agg_uncapped, NYC_CAP_MGD)
    assert np.allclose(agg_capped.to_numpy(), expected.to_numpy())


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_demand_scale_must_be_finite_and_positive(bad):
    with pytest.raises(ValueError, match="demand_scale"):
        ExtrapolatedDiversionPreprocessor(loc="nyc", demand_scale=bad)


# ---------------------------------------------------------------------------
# Ensemble class: per-realization scales, provenance dataset, overlap guard
# ---------------------------------------------------------------------------

def _write_ensemble_hdf5(path, realization_ids, start: str, end: str) -> None:
    """A node-first inflow HDF5 in the layout ``_extract_realization_from_open_file`` reads.

    Every realization carries the SAME synthetic NYC inflow, so the only
    between-realization differences are the seeded residual draws and the
    demand scale.
    """
    inflow = _synthetic_nyc_inflow(start, end)
    dates = np.array([d.strftime("%Y-%m-%d") for d in inflow.index], dtype="S10")
    labels = [str(r) for r in realization_ids]
    with h5py.File(path, "w") as f:
        for node in immediate_downstream_nodes_dict:
            g = f.create_group(node)
            g.attrs["column_labels"] = labels
            g.create_dataset("date", data=dates)
            # The NYC reservoirs sum to NYC_inflow; every other node is a small constant.
            values = (inflow.to_numpy() / len(nyc_reservoirs) if node in nyc_reservoirs
                      else np.full(len(inflow), 10.0))
            for label in labels:
                g.create_dataset(label, data=values.astype(np.float32))


def _register_flow_type(flow_type: str, directory) -> None:
    """Point pywrdrb's ``flows/{flow_type}`` shortcut at ``directory``."""
    cfg = pywrdrb.get_pn_config()
    cfg[f"flows/{flow_type}"] = str(directory)
    pywrdrb.load_pn_config(cfg)


def _ensemble_preprocessor(training_data, tmp_path, flow_type: str, realization_ids,
                           *, start: str = SYNTHETIC_START, end: str = SYNTHETIC_END,
                           **kwargs) -> ExtrapolatedDiversionEnsemblePreprocessor:
    """An ensemble preprocessor on a synthetic HDF5 under ``tmp_path/flow_type``."""
    training_flow, diversion = training_data
    flows_dir = tmp_path / flow_type
    flows_dir.mkdir(parents=True, exist_ok=True)
    hdf5 = flows_dir / "catchment_inflow_mgd.hdf5"
    _write_ensemble_hdf5(hdf5, realization_ids, start, end)
    _register_flow_type(flow_type, flows_dir)
    pp = ExtrapolatedDiversionEnsemblePreprocessor(
        loc="nyc", flow_type=flow_type, ensemble_hdf5_file=str(hdf5),
        realization_ids=list(realization_ids), use_mpi=False, **kwargs,
    )
    # Share the observed training data read by the module fixture instead of
    # re-reading the spreadsheet and the USGS table for every instance.
    pp.load_training_data = lambda: (training_flow.copy(), diversion.copy())
    return pp


def test_ensemble_demand_scales_scale_then_cap(training_data, tmp_path):
    # One flow_type for all three runs: the residual draws are seeded from
    # (seed, flow_type, realization_id), so the runs differ ONLY by the scale.
    flow_type = "demand_scale_test"
    unscaled = _ensemble_preprocessor(training_data, tmp_path, flow_type, [0],
                                      max_mean_demand=UNCAPPED)
    unscaled.load()
    unscaled.process()
    scaled = _ensemble_preprocessor(training_data, tmp_path, flow_type, [0],
                                    max_mean_demand=UNCAPPED, demand_scales={"0": 1.5})
    scaled.load()
    scaled.process()

    a = unscaled.ensemble_diversions["0"]
    b = scaled.ensemble_diversions["0"]
    assert (a.index == b.index).all()
    for col in NYC_COLUMNS:
        assert np.allclose(b[col].to_numpy(dtype=float), 1.5 * a[col].to_numpy(dtype=float),
                           equal_nan=True), col

    capped = _ensemble_preprocessor(training_data, tmp_path, flow_type, [0],
                                    demand_scales={"0": 1.5})
    capped.load()
    capped.process()
    agg = capped.ensemble_diversions["0"]["aggregate"].astype(float)
    assert (agg.resample("ME").mean() <= NYC_CAP_MGD + 1e-9).all()
    assert (b["aggregate"].astype(float).resample("ME").mean() > NYC_CAP_MGD).any()
    expected = b["aggregate"].astype(float) * _monthly_cap_factor(b["aggregate"].astype(float),
                                                                  NYC_CAP_MGD)
    assert np.allclose(agg.to_numpy(), expected.to_numpy())

    capped.save()
    out = tmp_path / flow_type / "diversion_nyc_extrapolated_mgd.hdf5"
    assert out.exists()
    with h5py.File(out, "r") as f:
        g = f["0"]
        assert float(g["demand_scale"][()]) == 1.5
        labels = [str(x) for x in g.attrs["column_labels"]]
        assert "demand_scale" not in labels
        assert "aggregate" in labels and "aggregate" in g
        assert np.allclose(g["aggregate"][:], agg.to_numpy())


def test_ensemble_unlisted_realizations_run_unscaled(training_data, tmp_path):
    pp = _ensemble_preprocessor(training_data, tmp_path, "demand_scale_test_two", [0, 1],
                                demand_scales={"1": 1.5})
    pp.load()
    pp.process()
    pp.save()
    assert pp._demand_scale_for("0") == 1.0
    assert pp._demand_scale_for(1) == 1.5
    out = tmp_path / "demand_scale_test_two" / "diversion_nyc_extrapolated_mgd.hdf5"
    with h5py.File(out, "r") as f:
        assert float(f["0"]["demand_scale"][()]) == 1.0
        assert float(f["1"]["demand_scale"][()]) == 1.5


def test_ensemble_rejects_a_non_positive_scale():
    with pytest.raises(ValueError, match="demand_scales"):
        ExtrapolatedDiversionEnsemblePreprocessor(
            loc="nyc", flow_type="nhmv10", ensemble_hdf5_file="unused.hdf5",
            realization_ids=[0], use_mpi=False, demand_scales={"0": 0.0},
        )


def test_ensemble_refuses_dates_inside_the_observed_window(training_data, tmp_path):
    pp = _ensemble_preprocessor(training_data, tmp_path, "demand_scale_test_overlap", [0],
                                start="2005-01-01", end="2006-12-31")
    pp.load()
    with pytest.raises(ValueError, match=r"Realization '0'"):
        pp.process()
