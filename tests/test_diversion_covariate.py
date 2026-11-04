"""
Tests that the NYC diversion regressions see ONE flow covariate everywhere.

The covariate is the sum of the inflows at the three NYC reservoir nodes of a
Pywr-DRB flow record (``nyc_inflow_covariate``). Training reads it from the
reconstruction's ``catchment_inflow_mgd.csv`` (``NYC_INFLOW_RECONSTRUCTION``);
the default (historic) extrapolation runs on that same record; the custom CSV
path sums the same nodes of ``flows/{flow_type}/gage_flow_mgd.csv``; the
ensemble path sums them from ``catchment_inflow_mgd.hdf5``. On the
reconstruction these must be the identical quantity, which holds because the
catchment inflow equals the gage flow at the three headwater reservoirs.
"""
import numpy as np
import pandas as pd

from pywrdrb.path_manager import get_pn_object
from pywrdrb.pre.extrapolate_nyc_nj_diversions import (
    NYC_INFLOW_RECONSTRUCTION,
    NYC_INFLOW_RECONSTRUCTION_FILE,
    ExtrapolatedDiversionPreprocessor,
    nyc_inflow_covariate,
)
from pywrdrb.pywr_drb_node_data import nyc_reservoirs

RECORD_START, RECORD_END = pd.Timestamp("1945-01-01"), pd.Timestamp("2023-12-31")


def _reconstruction_dir():
    return get_pn_object().sc.get(f"flows/{NYC_INFLOW_RECONSTRUCTION}")


def test_catchment_inflow_equals_gage_flow_at_the_nyc_reservoirs():
    d = _reconstruction_dir()
    gage = pd.read_csv(d / "gage_flow_mgd.csv", index_col=0, parse_dates=True)
    catch = pd.read_csv(d / NYC_INFLOW_RECONSTRUCTION_FILE, index_col=0, parse_dates=True)
    assert (gage.index == catch.index).all()
    for node in nyc_reservoirs:
        np.testing.assert_allclose(gage[node].to_numpy(dtype=float),
                                   catch[node].to_numpy(dtype=float), rtol=0, atol=1e-9)
    np.testing.assert_allclose(nyc_inflow_covariate(gage).to_numpy(),
                               nyc_inflow_covariate(catch).to_numpy(), rtol=0, atol=1e-9)


def test_training_historic_and_custom_covariates_are_the_same_quantity():
    train = ExtrapolatedDiversionPreprocessor(loc="nyc")
    training_flow, _diversion = train.load_training_data()
    historic = train.load_extrapolation_data()
    custom = ExtrapolatedDiversionPreprocessor(loc="nyc", flow_type=NYC_INFLOW_RECONSTRUCTION)
    custom_flow = custom.load_extrapolation_data()

    overlap = training_flow.index.intersection(custom_flow.index)
    assert len(overlap) == len(training_flow) == len(custom_flow) == len(historic)
    a = training_flow.loc[overlap, "NYC_inflow"].to_numpy(dtype=float)
    b = custom_flow.loc[overlap, "NYC_inflow"].to_numpy(dtype=float)
    c = historic.loc[overlap, "NYC_inflow"].to_numpy(dtype=float)
    assert abs(a.mean() - b.mean()) < 1e-9
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
    np.testing.assert_allclose(a, c, rtol=0, atol=1e-9)
    assert train.input_dirs["flow_extrapolation"] == train.input_dirs["flow_training"]
    assert str(train.input_dirs["flow_training"]).endswith(NYC_INFLOW_RECONSTRUCTION_FILE)


def test_training_covariate_covers_the_river_master_record():
    pp = ExtrapolatedDiversionPreprocessor(loc="nyc")
    training_flow, diversion = pp.load_training_data()
    assert training_flow.index.min() == RECORD_START
    assert training_flow.index.max() == RECORD_END
    cov = training_flow["NYC_inflow"]
    assert cov.notna().all() and (cov > 0).all()
    assert diversion.index.min() >= RECORD_START and diversion.index.max() <= RECORD_END


def test_covariate_is_the_three_node_sum_and_never_a_partial_sum():
    idx = pd.date_range("2000-01-01", periods=3, freq="D")
    df = pd.DataFrame({"cannonsville": [1.0, 2.0, np.nan],
                       "pepacton": [10.0, 20.0, 30.0],
                       "neversink": [100.0, 200.0, 300.0],
                       "other": [5.0, 5.0, 5.0]}, index=idx)
    cov = nyc_inflow_covariate(df)
    np.testing.assert_allclose(cov.iloc[:2].to_numpy(), [111.0, 222.0])
    assert np.isnan(cov.iloc[2])


def test_nj_branch_still_reads_the_usgs_record():
    pp = ExtrapolatedDiversionPreprocessor(loc="nj")
    assert str(pp.input_dirs["flow_training"]).endswith("streamflow_daily_usgs_mgd.csv")
    assert pp.input_dirs["flow_extrapolation"] == pp.input_dirs["flow_training"]
    assert pp.input_dirs["diversion"] == pp.input_dirs["flow_training"]
