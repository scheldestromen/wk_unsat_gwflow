import logging
import os

import hydropandas as hpd
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

from tools.root_zone.src.root_zone_model import RchLam

logger = logging.getLogger(__name__)


def get_station_recharge(
    Smax_I=0.5,
    Smax_R=100,
    lam=0.25,
    datespan=("2020-01-01", None),
    station_nr=260,
):
    """Return leak from rootzone for a weather station within datespan.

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
    station_nr: int or list of int
        Station number of weather station, see KNMI for list of stations.
        323 is used for Wilhelminadorp, 260 for De Bilt.
        if list of int, then the first is used for precipitation and the second for evaporation.
    Returns
    -------
    pd.DataFrame with meteodata at the station with field 'RCH' added.
    """
    # meteo_csv = os.path.join(dirs.data, "DeBilt.csv")
    # os.path.isfile(meteo_csv)
    # deBilt = pd.read_csv(meteo_csv, header=0, parse_dates=True, index_col=0)

    if type(station_nr) == int:
        # single station for precipitation and evaporation
        precip = hpd.PrecipitationObs.from_knmi(
            stn=station_nr,
            start=datespan[0],
            end=datespan[1],
        )
        evap = hpd.EvaporationObs.from_knmi(
            stn=station_nr,
            start=datespan[0],
            end=datespan[1],
        )
        # convert to mm/day
        precip = precip * 1000
        evap = evap * 1000
        meteo_df = pd.concat([precip["RH"], evap["EV24"]], axis=1)

    elif type(station_nr) == list and len(station_nr) > 1:
        # single station for precipitation and evaporation
        precip = hpd.PrecipitationObs.from_knmi(
            stn=station_nr[0],
            start=datespan[0],
            end=datespan[1],
            meteo_var="RD",
        )
        evap = hpd.EvaporationObs.from_knmi(
            stn=station_nr[1],
            start=datespan[0],
            end=datespan[1],
            meteo_var="EV24",
        )
        # convert to mm/day
        precip = precip * 1000
        evap = evap * 1000

        # --- Combine the two series into a single DataFrame
        # remove the time from both indices
        precip.index = precip.index.date
        evap.index = evap.index.date

        meteo_df = pd.concat([precip["RD"], evap["EV24"]], axis=1)
        meteo_df.rename(columns={"RD": "RH"}, inplace=True)
        meteo_df.index = pd.to_datetime(meteo_df.index)

        for idx in meteo_df.index:
            if np.isnan(meteo_df.loc[idx, "EV24"]):
                logger.warning(
                    "Missing EV24 data for %s; filling with previous day's value",
                    idx,
                )
                day_before = idx - pd.Timedelta(days=1)
                meteo_df.loc[idx, "EV24"] = meteo_df.loc[day_before, "EV24"]

    else:
        raise ValueError("station_nr must be int or list of int with at least 2 elements.")

    # --- Shorten the series for convenience
    if datespan[0]:
        meteo_df = meteo_df.loc[meteo_df.index >= np.datetime64(datespan[0])]
    if datespan[1]:
        meteo_df = meteo_df.loc[meteo_df.index <= np.datetime64(datespan[1])]

    # --- Get the recharge simulator
    # rch_simulator = RchEarth(Smax_I=Smax_I, Smax_R=Smax_R, lam=None)
    rch_simulator = RchLam(Smax_I=Smax_I, Smax_R=Smax_R, lam=lam)

    # --- Compute the recharge, see field 'RCH'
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
        os.path.join(save_folder, f"Kinematic_wave_soil {soil.code}_{name}.gif"),
        writer=writer,
    )
