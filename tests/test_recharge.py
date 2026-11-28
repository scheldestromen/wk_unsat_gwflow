import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import hydropandas as hpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wk_unsat_gwflow"))
from helper import get_recharge
from musflow_kinematic_wave import get_station_timeseries


class RechargeTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range("2020-01-01", periods=3)
        self.meteo = pd.DataFrame(
            {"RH": [2.0, 3.0, 4.0], "EV24": [1.0, 1.0, 1.0]},
            index=self.index,
        )

    def test_csv_and_station_series_produce_same_recharge(self):
        precip = hpd.PrecipitationObs(
            pd.DataFrame({"RD": [0.002, 0.003, 0.004]},
                         index=self.index + pd.Timedelta(hours=8)),
            unit="m",
        )
        evap = hpd.EvaporationObs(
            pd.DataFrame({"EV24": [0.001, 0.001, 0.001]}, index=self.index),
            unit="m",
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "meteo.csv"
            self.meteo.to_csv(path)
            csv = pd.read_csv(path, index_col=0, parse_dates=True)
            csv_result = get_recharge(csv["RH"], csv["EV24"])

        with patch.object(hpd.PrecipitationObs, "from_knmi", return_value=precip), \
             patch.object(hpd.EvaporationObs, "from_knmi", return_value=evap):
            p, e = get_station_timeseries(741, 323)
        pd.testing.assert_frame_equal(csv_result, get_recharge(p, e))
        self.assertEqual(csv_result["RH"].tolist(), [2.0, 3.0, 4.0])

    def test_station_selection(self):
        with patch.object(hpd.PrecipitationObs, "from_knmi") as precip, \
             patch.object(hpd.EvaporationObs, "from_knmi") as evap:
            get_station_timeseries(260)
            self.assertEqual(precip.call_args.kwargs["meteo_var"], "RH")
            self.assertEqual(evap.call_args.kwargs["stn"], 260)
            get_station_timeseries(741, 323)
            self.assertEqual(precip.call_args.kwargs["stn"], 741)
            self.assertEqual(precip.call_args.kwargs["meteo_var"], "RD")
            self.assertEqual(evap.call_args.kwargs["stn"], 323)

    def test_knmi_named_index_can_be_simulated(self):
        index = self.index.rename("YYYYMMDD")
        precip = pd.Series([2.0, 3.0, 4.0], index=index)
        evap = pd.Series([1.0, 1.0, 1.0], index=index)
        result = get_recharge(precip, evap)
        expected = get_recharge(self.meteo["RH"], self.meteo["EV24"])
        pd.testing.assert_frame_equal(result, expected)

    def test_missing_data_is_rejected_and_unknown_unit_warns(self):
        meteo = self.meteo.copy()
        meteo.loc[self.index[0], "EV24"] = float("nan")
        with self.assertRaisesRegex(ValueError, "missing values"):
            get_recharge(meteo["RH"], meteo["EV24"])
        precip = hpd.PrecipitationObs(self.meteo[["RH"]])
        evap = hpd.EvaporationObs(self.meteo[["EV24"]], unit="mm")
        with patch.object(hpd.PrecipitationObs, "from_knmi", return_value=precip), \
             patch.object(hpd.EvaporationObs, "from_knmi", return_value=evap), \
             self.assertLogs(level="WARNING") as logs:
            p, e = get_station_timeseries(260)
        self.assertIn("observation unit", logs.output[0])
        pd.testing.assert_frame_equal(
            get_recharge(p, e),
            get_recharge(self.meteo["RH"], self.meteo["EV24"]),
        )


if __name__ == "__main__":
    unittest.main()
