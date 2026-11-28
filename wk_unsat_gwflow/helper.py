import logging
import os
from pathlib import Path
import sys

import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

TOOLS_PARENT = Path(r"C:\data\python\cloned")
if str(TOOLS_PARENT) not in sys.path:
    sys.path.insert(0, str(TOOLS_PARENT))

# fmt: off
# isort: off
import wk_theoolsthoorn_tools as _wk_theoolsthoorn_tools
sys.modules.setdefault("tools", _wk_theoolsthoorn_tools)
from tools.root_zone.src.root_zone_model import RchLam
# isort: on
# fmt: on


def get_deBilt_recharge(Smax_I=0.5, Smax_R=100, lam=0.25, datespan=("2020-01-01", None)):
    """Return leak from rootzone for de Bilt within datespan.

    Parameters
    ----------
    Smax_I: float
        Capacity of interception reservoir [mm].
    Smax_R: float
        Capacity of root zone reservoir [mm].
    datespan: 2-tuple of datetime strings
        start and end date for simulation.
    lam: float  0.1 < lam <= 1
        Power in reduction of evaporation from root zone
        Ea = E (S/Smax)^lam

    Returns
    -------
    pd.DataFrame with fields in deBilt with field 'RCH' added.
    """
    meteo_csv = os.path.join(dirs.data, "DeBilt.csv")
    os.path.isfile(meteo_csv)
    deBilt = pd.read_csv(meteo_csv, header=0, parse_dates=True, index_col=0)

    return get_recharge(deBilt["RH"], deBilt["EV24"], Smax_I=Smax_I, Smax_R=Smax_R, lam=lam, datespan=datespan)


def get_recharge(
    precipitation,
    evaporation,
    Smax_I=0.5,
    Smax_R=100,
    lam=0.25,
    datespan=(None, None),
):
    """Calculate recharge from daily precipitation and evaporation.

    ``precipitation`` and ``evaporation`` are pandas Series in mm/day with
    datetime indexes. For a combined CSV such as deBilt.csv, read it with
    pandas and pass its RH and EV24 columns as the two series.
    ``Smax_I`` and ``Smax_R`` are reservoir capacities in mm, and ``lam`` is
    the evaporation reduction exponent. ``datespan`` limits the simulation
    to an inclusive (start, end) pair; either bound may be None.

    Returns a DataFrame containing RH, EV24, RCH and the other model outputs.
    """
    if not isinstance(precipitation, pd.Series) or not isinstance(evaporation, pd.Series):
        raise TypeError("precipitation and evaporation must be pandas Series")
    precip = precipitation.copy()
    evap = evaporation.copy()

    precip.index = pd.to_datetime(precip.index).normalize()
    evap.index = pd.to_datetime(evap.index).normalize()
    if precip.index.has_duplicates or evap.index.has_duplicates:
        raise ValueError(
            "precipitation and evaporation must contain at most one value per day")
    meteo_df = pd.concat(
        [precip.rename("RH"), evap.rename("EV24")],
        axis=1,
        join="outer",
    )
    meteo_df.sort_index(inplace=True)

    for idx in meteo_df.index[meteo_df["EV24"].isna()]:
        day_before = idx - pd.Timedelta(days=1)
        if day_before in meteo_df.index and pd.notna(meteo_df.at[day_before, "EV24"]):
            logging.warning(
                "Missing EV24 data for %s; filling with previous day's value", idx)
            meteo_df.at[idx, "EV24"] = meteo_df.at[day_before, "EV24"]

    if datespan[0]:
        meteo_df = meteo_df.loc[meteo_df.index >= pd.Timestamp(datespan[0])]
    if datespan[1]:
        meteo_df = meteo_df.loc[meteo_df.index <= pd.Timestamp(datespan[1])]

    if len(meteo_df) < 2:
        raise ValueError("at least two daily observations are required")
    if meteo_df.isna().any().any():
        raise ValueError(
            "precipitation or evaporation data contains missing values")

    meteo_df.index.name = None
    rch_simulator = RchLam(Smax_I=Smax_I, Smax_R=Smax_R, lam=lam)
    return rch_simulator.simulate(meteo_df)


def get_animatie_by_frames(
    save_folder, fig, init_func, update_func, selected_frames, soil, name
):
    animation = FuncAnimation(
        fig,
        update_func,
        frames=selected_frames,
        init_func=init_func,
        blit=True,
        repeat=False,
    )
    writer = PillowWriter(
        fps=10,
        metadata={"artist": "Me"},
        bitrate=1800,
    )
    animation.save(
        os.path.join(
            save_folder, f"Kinematic_wave_soil {soil.code}_{name}.gif"),
        writer=writer,
    )
