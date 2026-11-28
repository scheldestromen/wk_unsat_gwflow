"""Run and plot levee water-balance calculations."""

import argparse
import cProfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from io import StringIO
import logging
from pathlib import Path
import pstats
import sys
from typing import Any, Literal, TypedDict

import hydropandas as hpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import LinearLocator

TOOLS_PARENT = Path(r"C:\data\python\cloned")
if str(TOOLS_PARENT) not in sys.path:
    sys.path.insert(0, str(TOOLS_PARENT))

# fmt: off
# isort: off
import wk_theoolsthoorn_tools as _wk_theoolsthoorn_tools
sys.modules.setdefault("tools", _wk_theoolsthoorn_tools)

from helper import get_recharge
from wk_theoolsthoorn_tools.Stromingen.Munsflow95.src.Munsflow import simulate_munsflow
from wk_theoolsthoorn_tools.Stromingen.Kinematic_wave.src.kinematic_wave import (
    Kinematic_wave,
    make_animation,
)
from wk_theoolsthoorn_tools.soils.src.NL_soils import Soil
# isort: on
# fmt: on

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CalculationInputs:
    """Parameters that identify and configure one model calculation."""

    soil_code: str
    station_nr: tuple[int, int]
    start_date: str
    end_date: str
    Smax_I: float
    Smax_R: float
    lam: float
    z0: float
    zwt: float
    q_avg_cm: float
    initial_flux_cm_d: float
    recharge: pd.DataFrame
    profile_points: int = 2

    @property
    def run_id(self) -> str:
        return self.soil_code


@dataclass
class CalculationBookkeeping:
    """Inputs and indexed time series for one calculation run."""

    inputs: CalculationInputs
    model_outputs: dict[str, dict[str, pd.Series]]


class ModelLocation(TypedDict):
    zwt: float
    model_width: float
    name: str
    color: str


class ObservationInfo(TypedDict):
    filename: str
    color: str


OBSERVATION_INFO: dict[str, ObservationInfo] = {
    "BIB": {
        "filename": "Os_dp941-0_BIB_H.csv",
        "color": "tab:blue",
    },
    "KR": {
        "filename": "Os_dp941-0_KR_H.csv",
        "color": "tab:green",
    },
}

RECHARGE_COLORS = {
    "RH": "tab:brown",
    "EV24": "tab:pink",
    "RCH": "tab:cyan",
}


def get_station_timeseries(
    precip_station_nr=260,
    evap_station_nr=None,
    datespan=("2020-01-01", None),
) -> tuple[pd.Series, pd.Series]:
    """Fetch daily KNMI precipitation and evaporation as Series in mm/day.

    With no evaporation station, use the same weather station and RH. When an
    evaporation station is specified, use RD from the precipitation station.
    """
    meteo_var = "RH" if evap_station_nr is None else "RD"
    if evap_station_nr is None:
        evap_station_nr = precip_station_nr
    precip = hpd.PrecipitationObs.from_knmi(
        stn=precip_station_nr,
        start=datespan[0],
        end=datespan[1],
        meteo_var=meteo_var,
    )
    evap = hpd.EvaporationObs.from_knmi(
        stn=evap_station_nr,
        start=datespan[0],
        end=datespan[1],
        meteo_var="EV24",
    )

    def to_mm_per_day(obs, column):
        if obs.unit == "m":
            factor = 1000
        elif obs.unit == "mm":
            factor = 1
        else:
            logging.warning(
                "%s expected observation unit 'm' or 'mm' not found, factor 1 used",
                column,
            )
            factor = 1
        return obs[column].copy() * factor

    return to_mm_per_day(precip, meteo_var), to_mm_per_day(evap, "EV24")


def load_recharge(inputs: Mapping[str, Any]) -> pd.DataFrame:
    datespan = (inputs["start_date"], inputs["end_date"])
    precip, evap = get_station_timeseries(
        precip_station_nr=inputs["station_nr"][0],
        evap_station_nr=inputs["station_nr"][1],
        datespan=datespan,
    )
    return get_recharge(
        precip,
        evap,
        Smax_I=inputs["Smax_I"],
        Smax_R=inputs["Smax_R"],
        lam=inputs["lam"],
        datespan=datespan,
    )


def _make_recharge_scenario(
    recharge: pd.DataFrame,
    scenario_name: str,
    *,
    spike_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    if scenario_name == "normal":
        return recharge.copy()
    if scenario_name != "spike_40_mm_d":
        raise ValueError(f"Unknown recharge scenario: {scenario_name}")
    if not isinstance(recharge.index, pd.DatetimeIndex):
        raise TypeError("Recharge data needs a DatetimeIndex")
    if "RCH" not in recharge.columns:
        raise ValueError("Recharge data must contain an 'RCH' column")

    missing_dates = spike_dates.difference(recharge.index)
    if not missing_dates.empty:
        raise ValueError(
            "Recharge data is missing spike dates: "
            f"{', '.join(date.strftime('%Y-%m-%d') for date in missing_dates)}"
        )

    scenario_recharge = recharge.copy()
    scenario_recharge.loc[spike_dates, "RCH"] = 40.0
    return scenario_recharge


def load_observations(data_path: Path) -> dict[str, pd.Series]:
    observations = {}
    for location, info in OBSERVATION_INFO.items():
        path = data_path / info["filename"]
        data = pd.read_csv(path, index_col=0, parse_dates=True)
        water_level = data["gwl_mnap"]
        if location == "BIB":
            water_level = water_level.resample("D").mean()
        observations[location] = water_level
    return observations


def save_kinematic_animation(
    inputs: CalculationInputs,
    kwave: Kinematic_wave,
    soil: Soil,
    save_folder: Path,
) -> None:
    fig, init_func, update_func, _ = make_animation(
        kwave.profiles,
        soil,
        kwave.zwt,
    )
    logger.info(
        "Creating animation for %s (%d frames)",
        inputs.run_id,
        len(kwave.profiles),
    )
    animation = FuncAnimation(
        fig,
        update_func,
        frames=len(kwave.profiles),
        init_func=init_func,
        blit=True,
        repeat=False,
    )
    writer = PillowWriter(
        fps=15,
        metadata={"artist": "Me"},
        bitrate=1800,
    )
    animation.save(
        save_folder / f"Kinematic_wave_soil {inputs.run_id}.gif",
        writer=writer,
    )
    plt.close(fig)
    logger.info("Animation saved for %s", inputs.run_id)


def run_calculation(
    inputs: CalculationInputs,
    save_folder: Path,
    run_animation: bool = False,
) -> CalculationBookkeeping:
    """Run both models once and return the input/output bookkeeping."""
    soil = Soil(inputs.soil_code)
    recharge = inputs.recharge.loc[:, ["RH", "EV24", "RCH"]].copy()

    kwave = Kinematic_wave(
        soil=soil,
        z0=inputs.z0,
        zwt=inputs.zwt,
        N=inputs.profile_points,
    )
    initial_theta = soil.theta_fr_K(inputs.initial_flux_cm_d)
    kwave.profile["thetaL"] = initial_theta
    kwave.profile["thetaR"] = initial_theta
    kinematic_result = kwave.simulate(recharge.copy())

    munsflow_q_cm_d = simulate_munsflow(
        recharge,
        soil=soil,
        z=inputs.zwt - inputs.z0,
        q_avg_cm=inputs.q_avg_cm,
    )

    if run_animation:
        save_kinematic_animation(inputs, kwave, soil, save_folder)
    else:
        logger.info("Skipping animation")

    volume = kwave.get_Vol()
    profile_volume_cm = pd.Series(
        10 * volume["V"],
        index=pd.DatetimeIndex(volume["date"]),
        name="profile_volume_cm",
    )
    kinematic_q_mm_d = pd.Series(
        kinematic_result["qwt"].to_numpy(),
        index=pd.DatetimeIndex(kinematic_result["index"]),
        name="qwt_mm_d",
    )
    munsflow_q_mm_d = (munsflow_q_cm_d * 10).rename("qwt_mm_d")

    model_outputs = {
        "kinematic_wave": {
            "qwt_mm_d": kinematic_q_mm_d,
            "qwt_cumulative_mm": kinematic_q_mm_d.cumsum().rename(
                "qwt_cumulative_mm"
            ),
            "profile_volume_cm": profile_volume_cm,
        },
        "munsflow": {
            "qwt_cm_d": munsflow_q_cm_d.rename("qwt_cm_d"),
            "qwt_mm_d": munsflow_q_mm_d,
            "qwt_cumulative_mm": munsflow_q_mm_d.cumsum().rename(
                "qwt_cumulative_mm"
            ),
        },
    }

    return CalculationBookkeeping(
        inputs=inputs,
        model_outputs=model_outputs,
    )


def save_calculation_series(
    calculation: CalculationBookkeeping,
    save_folder: Path,
) -> Path:
    series = {
        "RH_mm_d": calculation.inputs.recharge["RH"],
        "EV24_mm_d": calculation.inputs.recharge["EV24"],
        "RCH_mm_d": calculation.inputs.recharge["RCH"],
    }
    for model_name, outputs in calculation.model_outputs.items():
        series.update(
            {
                f"{model_name}_{name}": value
                for name, value in outputs.items()
            }
        )

    path = save_folder / f"model_series_{calculation.inputs.run_id}.csv"
    pd.concat(series, axis=1).to_csv(path, index_label="date")
    logger.info("Saved model series to %s", path)
    return path


def _save_figure(
    fig,
    path: Path,
    close_figures: bool = True,
) -> Path:
    try:
        fig.tight_layout()
        fig.savefig(path)
        logger.info("Saved plot to %s", path)
    except Exception as e:
        logger.error("Failed to save figure to %s: %s", path, e)
    finally:
        if close_figures:
            plt.close(fig)

    return path


def _set_time_limits(ax, inputs: CalculationInputs) -> None:
    ax.set_xlim(
        np.datetime64(inputs.start_date),
        np.datetime64(inputs.end_date),
    )


def _finish_plot(
    fig,
    supplied_ax: Axes | None,
    path: Path,
    close_figures: bool = True,
) -> Path | Axes:
    if supplied_ax is not None:
        return supplied_ax
    return _save_figure(fig, path, close_figures)


def _add_model_input_summary(
    ax: Axes,
    calculation: CalculationBookkeeping,
    model_set_label: str | None = None,
) -> None:
    inputs = calculation.inputs
    recharge_values = pd.to_numeric(
        inputs.recharge["RCH"],
        errors="raise",
    ).dropna()
    if recharge_values.empty:
        recharge_summary = "RCH min/mean/max: n/a"
    else:
        recharge_summary = (
            f"RCH min/mean/max: {recharge_values.min():g} / "
            f"{recharge_values.mean():g} / {recharge_values.max():g} mm/d"
        )

    summary_lines = []
    if model_set_label is not None:
        summary_lines.append(f"Input set: {model_set_label}")
    summary_lines.extend(
        [
            f"Kinematic wave: soil={inputs.soil_code}, z0={inputs.z0:g}, "
            f"zwt={inputs.zwt:g}, N={inputs.profile_points}, "
            f"initial_flux={inputs.initial_flux_cm_d:g} cm/d",
            f"Munsflow: soil={inputs.soil_code}, "
            f"z={inputs.zwt - inputs.z0:g}, q_avg={inputs.q_avg_cm:g} cm",
            f"station: {inputs.station_nr}; "
            f"period: {inputs.start_date} to {inputs.end_date}",
            (
                f"Recharge setup: Smax_I={inputs.Smax_I:g}, "
                f"Smax_R={inputs.Smax_R:g}, lam={inputs.lam:g}"
            ),
            recharge_summary,
        ]
    )
    summary = "\n".join(summary_lines)
    ax.text(
        0.01,
        0.02,
        summary,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        zorder=20,
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "white",
            "edgecolor": "gray",
            "alpha": 0.85,
        },
    )


def plot_recharge(
    calculation: CalculationBookkeeping,
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> Path | Axes:
    inputs = calculation.inputs
    recharge = inputs.recharge
    supplied_ax = ax
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    precip_ax = ax.twinx()
    precip_ax.set_zorder(ax.get_zorder() - 1)
    ax.patch.set_visible(False)
    ax.spines["right"].set_visible(False)
    precip_ax.spines["left"].set_visible(False)

    precip_bars = precip_ax.bar(
        recharge.index,
        recharge["RH"],
        width=0.9,
        label="precip",
        color=RECHARGE_COLORS["RH"],
        alpha=0.45,
        zorder=1,
    )
    evaporation_bars = ax.bar(
        recharge.index,
        recharge["EV24"],
        width=0.6,
        label="evap",
        color=RECHARGE_COLORS["EV24"],
        zorder=2,
    )
    recharge_bars = ax.bar(
        recharge.index,
        recharge["RCH"],
        width=0.3,
        label="recharge",
        color=RECHARGE_COLORS["RCH"],
        zorder=3,
    )
    precip_ax.invert_yaxis()
    ax.yaxis.set_major_locator(LinearLocator(6))
    precip_ax.yaxis.set_major_locator(LinearLocator(6))
    ax.set_ylabel("evaporation / recharge [mm/d]")
    precip_ax.set_ylabel("precip [mm/d]")
    ax.set_xlabel("time")
    ax.set_axisbelow(True)
    ax.grid(True)
    ax.legend(
        [precip_bars, evaporation_bars, recharge_bars],
        ["precip", "evap", "recharge"],
    )
    ax.set_title("Meteorological data and recharge")
    _set_time_limits(ax, inputs)
    return _finish_plot(
        fig,
        supplied_ax,
        save_folder / f"meteo_rch_{inputs.run_id}.png",
        close_figures,
    )


def _plot_model_discharge(
    calculation: CalculationBookkeeping,
    observations: dict[str, pd.Series],
    model_name: str,
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> Path | Axes:
    inputs = calculation.inputs
    discharge = calculation.model_outputs[model_name]["qwt_mm_d"]
    if ax is None:
        fig, (ax_q, ax_observations) = plt.subplots(2, 1, sharex=True)
    else:
        fig = ax.figure
        ax_q = ax
        ax_observations = ax

    ax_q.plot(discharge.index, discharge, label=f"qwt, {model_name}")
    for name, water_level in observations.items():
        ax_observations.plot(water_level.index, water_level, label=name)

    if ax is None:
        ax_q.set_ylabel("q [mm/d]")
        ax_q.grid(True)
        ax_q.legend()
        ax_observations.set_ylabel("groundwater level [m NAP]")
        ax_observations.set_xlabel("time")
        ax_observations.grid(True)
        ax_observations.legend()
        _set_time_limits(ax_observations, inputs)
        fig.suptitle(
            f"{model_name}: water-table flux and observed water levels "
            f"(z0={inputs.z0} cm, zwt={inputs.zwt} cm)"
        )
    else:
        ax.set_ylabel("q [mm/d] / groundwater level [m NAP]")
        ax.set_xlabel("time")
        ax.grid(True)
        ax.legend()
        ax.set_title(
            f"{model_name}: water-table flux and observed water levels "
            f"(z0={inputs.z0} cm, zwt={inputs.zwt} cm)"
        )
        _set_time_limits(ax, inputs)
    return _finish_plot(
        fig,
        ax,
        save_folder / f"qwt_{model_name}_{inputs.run_id}.png",
        close_figures,
    )


def plot_kinematic_discharge(
    calculation: CalculationBookkeeping,
    observations: dict[str, pd.Series],
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> Path | Axes:
    return _plot_model_discharge(
        calculation,
        observations,
        "kinematic_wave",
        save_folder,
        ax,
        close_figures,
    )


def plot_munsflow_discharge(
    calculation: CalculationBookkeeping,
    observations: dict[str, pd.Series],
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> Path | Axes:
    return _plot_model_discharge(
        calculation,
        observations,
        "munsflow",
        save_folder,
        ax,
        close_figures,
    )


def _plot_model_cumulative_flux(
    calculation: CalculationBookkeeping,
    model_name: str,
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> Path | Axes:
    inputs = calculation.inputs
    outputs = calculation.model_outputs[model_name]
    supplied_ax = ax
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    ax.plot(
        inputs.recharge.index,
        inputs.recharge["RCH"].cumsum(),
        label="root-zone recharge",
    )
    ax.plot(
        outputs["qwt_cumulative_mm"].index,
        outputs["qwt_cumulative_mm"],
        label=f"qwt, {model_name}",
    )
    ax.set_title(f"Cumulative fluxes, {model_name}")
    ax.set_ylabel("cumulative flux [mm]")
    ax.set_xlabel("time")
    ax.grid(True)
    ax.legend()
    _set_time_limits(ax, inputs)
    return _finish_plot(
        fig,
        supplied_ax,
        save_folder / f"qwt_{model_name}_cumulative_{inputs.run_id}.png",
        close_figures,
    )


def plot_kinematic_cumulative_flux(
    calculation: CalculationBookkeeping,
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> Path | Axes:
    return _plot_model_cumulative_flux(
        calculation,
        "kinematic_wave",
        save_folder,
        ax,
        close_figures,
    )


def plot_munsflow_cumulative_flux(
    calculation: CalculationBookkeeping,
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> Path | Axes:
    return _plot_model_cumulative_flux(
        calculation,
        "munsflow",
        save_folder,
        ax,
        close_figures,
    )


def plot_kinematic_profile_volume(
    calculation: CalculationBookkeeping,
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> Path | Axes:
    inputs = calculation.inputs
    volume = calculation.model_outputs["kinematic_wave"]["profile_volume_cm"]
    supplied_ax = ax
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    ax.plot(volume.index, volume, label="volume")
    ax.set_title(f"Kinematic-wave profile volume, {inputs.run_id}")
    ax.set_ylabel("volume [cm]")
    ax.set_xlabel("time")
    ax.grid(True)
    ax.legend()
    _set_time_limits(ax, inputs)
    return _finish_plot(
        fig,
        supplied_ax,
        save_folder / f"vol_in_profile_{inputs.run_id}.png",
        close_figures,
    )


def plot_calculation_results(
    calculation: CalculationBookkeeping,
    observations: dict[str, pd.Series],
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> list[Path | Axes]:
    """Create plots and close saved figures by default."""
    return [
        plot_recharge(
            calculation,
            save_folder,
            ax,
            close_figures,
        ),
        plot_kinematic_discharge(
            calculation,
            observations,
            save_folder,
            ax,
            close_figures,
        ),
        plot_munsflow_discharge(
            calculation,
            observations,
            save_folder,
            ax,
            close_figures,
        ),
        plot_kinematic_cumulative_flux(
            calculation,
            save_folder,
            ax,
            close_figures,
        ),
        plot_munsflow_cumulative_flux(
            calculation,
            save_folder,
            ax,
            close_figures,
        ),
        plot_kinematic_profile_volume(
            calculation,
            save_folder,
            ax,
            close_figures,
        ),
    ]


def plot_scenario_comparison(
    calculations: list[CalculationBookkeeping],
    *,
    output_key: str,
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> Path | Axes:
    """Compare one stored output across scenarios and all models."""
    series_to_plot = [
        (calculation, model_name, outputs[output_key])
        for calculation in calculations
        for model_name, outputs in calculation.model_outputs.items()
        if output_key in outputs
    ]
    if not series_to_plot:
        raise ValueError(
            f"No model output named {output_key!r} in the supplied calculations"
        )

    supplied_ax = ax
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    for calculation, model_name, series in series_to_plot:
        ax.plot(
            series.index,
            series,
            label=f"{model_name} ({calculation.inputs.soil_code})",
        )

    ax.set_title(f"Scenario comparison: {output_key}")
    ax.set_ylabel(output_key)
    ax.set_xlabel("time")
    ax.grid(True)
    ax.legend(title="model (soil code)")
    _set_time_limits(ax, calculations[0].inputs)
    soil_codes = "_".join(
        calculation.inputs.soil_code for calculation in calculations
    )
    return _finish_plot(
        fig,
        supplied_ax,
        save_folder / f"comparison_{output_key}_{soil_codes}.png",
        close_figures,
    )


def plot_scaled_stacked_fluxes(
    scaled_calculations: list[
        tuple[CalculationBookkeeping, float, str, str]
    ],
    model_name: str,
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> Path | Axes:
    """Plot model-width-scaled daily fluxes as a stacked area chart."""
    if not scaled_calculations:
        raise ValueError("At least one scaled calculation is required")

    daily_fluxes = []
    labels = []
    colors = []
    for calculation, model_width, name, color in scaled_calculations:
        outputs = calculation.model_outputs[model_name]
        daily_fluxes.append(outputs["qwt_mm_d"] * model_width)
        labels.append(name)
        colors.append(color)

    dates = daily_fluxes[0].index
    if any(not series.index.equals(dates) for series in daily_fluxes[1:]):
        raise ValueError("Scaled daily fluxes must share the same date index")

    if ax is None:
        fig, ax_flux = plt.subplots()
    else:
        fig = ax.figure
        ax_flux = ax
    ax_flux.stackplot(
        dates,
        *(series.to_numpy() for series in daily_fluxes),
        labels=labels,
        colors=colors,
        alpha=0.65,
    )
    ax_flux.set_ylabel("scaled daily flux [mm/d]")
    ax_flux.set_xlabel("time")
    ax_flux.grid(True)
    ax_flux.legend(title="model location")
    ax_flux.set_title(f"{model_name}: scaled fluxes by zwt")
    _set_time_limits(ax_flux, scaled_calculations[0][0].inputs)
    soil_code = scaled_calculations[0][0].inputs.soil_code
    return _finish_plot(
        fig,
        ax,
        save_folder / f"scaled_stacked_fluxes_{model_name}_{soil_code}.png",
        close_figures,
    )


def plot_observations(
    calculation: CalculationBookkeeping,
    observations: dict[str, pd.Series],
    save_folder: Path,
    ax: Axes | None = None,
    close_figures: bool = True,
) -> Path | Axes:
    inputs = calculation.inputs
    supplied_ax = ax
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    for name, water_level in observations.items():
        ax.plot(
            water_level.index,
            water_level,
            label=name,
            color=OBSERVATION_INFO[name]["color"],
        )
    ax.set_ylabel("groundwater level [m NAP]")
    ax.set_xlabel("time")
    ax.grid(True)
    ax.legend()
    ax.set_title("Observed groundwater levels")
    _set_time_limits(ax, inputs)
    return _finish_plot(
        fig,
        supplied_ax,
        save_folder / f"observations_{inputs.run_id}.png",
        close_figures,
    )


def plot_model_location_overview(
    scaled_calculations: list[
        tuple[CalculationBookkeeping, float, str, str]
    ],
    observations: dict[str, pd.Series],
    save_folder: Path,
    ax: Sequence[Axes] | None = None,
    scenario_label: str | None = None,
    close_figures: bool = True,
) -> Path | tuple[Axes, ...]:
    """Plot model results and close the saved overview by default."""
    if not scaled_calculations:
        raise ValueError("At least one scaled calculation is required")

    supplied_axes = ax
    if ax is None:
        fig, created_axes = plt.subplots(4, 1, sharex=True, figsize=(12, 12))
        axes = tuple(created_axes)
    else:
        axes = tuple(ax)
        if len(axes) != 4:
            raise ValueError("The overview requires exactly four Axes")
        fig = axes[0].figure
        if any(axis.figure is not fig for axis in axes):
            raise ValueError(
                "All overview Axes must belong to the same figure")
        if any(
            not axes[0].get_shared_x_axes().joined(axes[0], axis)
            for axis in axes[1:]
        ):
            raise ValueError("Overview Axes must share the x-axis")

    reference_calculation = scaled_calculations[0][0]
    plot_scaled_stacked_fluxes(
        scaled_calculations,
        "kinematic_wave",
        save_folder,
        ax=axes[0],
    )
    plot_scaled_stacked_fluxes(
        scaled_calculations,
        "munsflow",
        save_folder,
        ax=axes[1],
    )
    shared_y_limits = (
        min(axis.get_ylim()[0] for axis in axes[:2]),
        max(axis.get_ylim()[1] for axis in axes[:2]),
    )
    for axis in axes[:2]:
        axis.set_ylim(shared_y_limits)
    plot_observations(
        reference_calculation,
        observations,
        save_folder,
        ax=axes[2],
    )
    plot_recharge(
        reference_calculation,
        save_folder,
        ax=axes[3],
    )
    axes[3].set_title("Meteorological data and recharge")
    _add_model_input_summary(
        axes[3],
        reference_calculation,
        model_set_label=scenario_label,
    )
    for axis in axes[:-1]:
        axis.set_xlabel("")

    title = f"Model-location overview ({reference_calculation.inputs.soil_code})"
    if scenario_label:
        title = f"{title}: {scenario_label}"
    fig.suptitle(title)
    if supplied_axes is not None:
        return axes
    scenario_suffix = (
        f"_{scenario_label.replace('=', '_')}" if scenario_label else ""
    )
    return _save_figure(
        fig,
        save_folder
        / f"model_location_overview_{reference_calculation.inputs.soil_code}"
        f"{scenario_suffix}.png",
        close_figures,
    )


def calculate_change_correlation(
    model_flux: pd.Series,
    observed_groundwater: pd.Series,
    period_days: int = 10,
) -> float:
    """Correlate changes between period means, independent of absolute levels."""
    if period_days < 1:
        raise ValueError("period_days must be at least 1")
    if not isinstance(model_flux.index, pd.DatetimeIndex) or not isinstance(
        observed_groundwater.index, pd.DatetimeIndex
    ):
        raise TypeError(
            "Model flux and observations need DatetimeIndex values")

    aligned = pd.concat(
        [model_flux.rename("model_flux"),
         observed_groundwater.rename("observed_groundwater")],
        axis=1,
        join="inner",
    ).sort_index().dropna()
    if aligned.empty:
        return float("nan")
    period_offsets = (
        (aligned.index - aligned.index[0]).days // period_days
    )
    period_starts = aligned.index[0] + pd.to_timedelta(
        period_offsets * period_days,
        unit="D",
    )
    period_means = aligned.groupby(period_starts).mean()
    consecutive_periods = (
        period_means.index.to_series().diff()
        == pd.Timedelta(days=period_days)
    )
    changes = period_means.diff().loc[consecutive_periods].dropna()
    if len(changes) < 3 or changes.nunique().lt(2).any():
        return float("nan")
    return float(changes["model_flux"].corr(changes["observed_groundwater"]))


def plot_scenario_sweep_overview(
    scenarios: dict[
        str, list[tuple[CalculationBookkeeping, float, str, str]]
    ],
    varied_parameter: Literal["q_avg_cm", "soil_code", "recharge"],
    observations: dict[str, pd.Series],
    save_folder: Path,
    ax: Sequence[Axes] | None = None,
    close_figures: bool = True,
    change_period_days: int = 10,
    include_change_correlation: bool = False,
    spike_dates: pd.DatetimeIndex | None = None,
) -> Path | tuple[Axes, ...]:
    """Compare summed location fluxes for every scenario in one sweep."""
    if not scenarios or any(not results for results in scenarios.values()):
        raise ValueError("Each scenario must contain at least one model run")
    if include_change_correlation and change_period_days < 1:
        raise ValueError("change_period_days must be at least 1")
    if include_change_correlation and "BIB" not in observations:
        raise ValueError("The BIB groundwater observation series is required")

    supplied_axes = ax
    if ax is None:
        fig, created_axes = plt.subplots(4, 1, sharex=True, figsize=(12, 12))
        axes = tuple(created_axes)
    else:
        axes = tuple(ax)
        if len(axes) != 4:
            raise ValueError("The overview requires exactly four Axes")
        fig = axes[0].figure
        if any(axis.figure is not fig for axis in axes):
            raise ValueError(
                "All overview Axes must belong to the same figure")
        if any(
            not axes[0].get_shared_x_axes().joined(axes[0], axis)
            for axis in axes[1:]
        ):
            raise ValueError("Overview Axes must share the x-axis")

    first_scenario_label, first_scenario_runs = next(iter(scenarios.items()))
    reference_calculation = first_scenario_runs[0][0]
    model_colors = {
        "kinematic_wave": "tab:blue",
        "munsflow": "tab:orange",
    }
    for axis, model_name in zip(axes[:2], model_colors):
        for color, (scenario_label, scaled_calculations) in zip(
            plt.get_cmap("tab10").colors,
            scenarios.items(),
        ):
            location_fluxes = [
                calculation.model_outputs[model_name]["qwt_mm_d"]
                * model_width
                for calculation, model_width, _, _ in scaled_calculations
            ]
            dates = location_fluxes[0].index
            if any(
                not flux.index.equals(dates)
                for flux in location_fluxes[1:]
            ):
                raise ValueError(
                    "Location fluxes must share the same date index"
                )
            total_flux = location_fluxes[0].copy()
            for flux in location_fluxes[1:]:
                total_flux = total_flux.add(flux)
            line_label = scenario_label
            if include_change_correlation:
                change_correlation = calculate_change_correlation(
                    total_flux,
                    observations["BIB"],
                    period_days=change_period_days,
                )
                correlation_label = (
                    f"{change_period_days}d change r={change_correlation:.2f}"
                    if np.isfinite(change_correlation)
                    else f"{change_period_days}d change r=n/a"
                )
                line_label = f"{scenario_label} ({correlation_label})"
            axis.plot(
                total_flux.index,
                total_flux,
                label=line_label,
                color=color,
            )

        axis.set_title(f"{model_name}: summed location flux")
        axis.set_ylabel("summed scaled flux [mm/d]")
        axis.grid(True)
        axis.legend()
        _set_time_limits(axis, reference_calculation.inputs)

    shared_y_limits = (
        min(axis.get_ylim()[0] for axis in axes[:2]),
        max(axis.get_ylim()[1] for axis in axes[:2]),
    )
    for axis in axes[:2]:
        axis.set_ylim(shared_y_limits)

    plot_observations(
        reference_calculation,
        observations,
        save_folder,
        ax=axes[2],
    )
    plot_recharge(
        reference_calculation,
        save_folder,
        ax=axes[3],
    )
    axes[3].set_title("Meteorological data and recharge")
    _add_model_input_summary(
        axes[3],
        reference_calculation,
        model_set_label=first_scenario_label,
    )
    if spike_dates is not None:
        for axis in axes:
            for spike_date in spike_dates:
                axis.axvline(
                    spike_date,
                    color="black",
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.7,
                    zorder=10,
                    label="recharge peak added" if spike_date == spike_dates[0] else None,
                )
    for axis in axes[:-1]:
        axis.set_xlabel("")
    fig.suptitle(f"Scenario comparison: {varied_parameter}")

    if supplied_axes is not None:
        return axes
    return _save_figure(
        fig,
        save_folder / f"scenario_sweep_{varied_parameter}.png",
        close_figures,
    )


def run_scenario_variation(
    base_inputs: CalculationInputs,
    varied_parameter: Literal["q_avg_cm", "soil_code", "recharge"],
    values: list[float | str] | Mapping[str, pd.DataFrame],
    model_locations: list[ModelLocation],
    observations: dict[str, pd.Series],
    save_folder: Path,
    run_animation: bool = False,
    close_figures: bool = True,
    change_period_days: int = 10,
    include_change_correlation: bool = False,
    spike_dates: pd.DatetimeIndex | None = None,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Run scenario variations and return the comparison figure and axes."""
    if not values:
        raise ValueError("At least one scenario value is required")

    scenario_options: list[tuple[float | str, pd.DataFrame]] = []
    if varied_parameter == "recharge":
        if not isinstance(values, Mapping):
            raise TypeError(
                "Recharge variations must map scenario names to DataFrames"
            )
        scenario_options.extend(values.items())
    else:
        if isinstance(values, Mapping):
            raise TypeError(
                "Input variations must be provided as a list of values"
            )
        scenario_options.extend(
            (value, base_inputs.recharge) for value in values
        )

    scenarios = {}
    for value, scenario_recharge in scenario_options:
        if varied_parameter == "recharge":
            scenario_inputs = replace(
                base_inputs,
                recharge=scenario_recharge,
            )
            value_label = value
        else:
            scenario_inputs = replace(
                base_inputs,
                **{varied_parameter: value},
            )
            value_label = (
                f"{value:g}" if isinstance(value, (int, float)) else value
            )
        scenario_label = f"{varied_parameter}={value_label}"
        logger.info("Running scenario %s", scenario_label)
        scaled_calculations = []

        for model_location in model_locations:
            location_inputs = replace(
                scenario_inputs,
                zwt=model_location["zwt"],
            )
            calculation = run_calculation(
                location_inputs,
                save_folder,
                run_animation=run_animation,
            )
            scaled_calculations.append(
                (
                    calculation,
                    model_location["model_width"],
                    model_location["name"],
                    model_location["color"],
                )
            )

        scenarios[scenario_label] = scaled_calculations
        plot_model_location_overview(
            scaled_calculations,
            observations,
            save_folder,
            scenario_label=scenario_label,
            close_figures=close_figures,
        )
        logger.info("Completed scenario %s", scenario_label)

    fig, created_axes = plt.subplots(
        4,
        1,
        sharex=True,
        figsize=(12, 12),
    )
    axes = tuple(created_axes)
    plot_scenario_sweep_overview(
        scenarios,
        varied_parameter,
        observations,
        save_folder,
        ax=axes,
        close_figures=close_figures,
        change_period_days=change_period_days,
        include_change_correlation=include_change_correlation,
        spike_dates=spike_dates,
    )
    _save_figure(
        fig,
        save_folder / f"scenario_sweep_{varied_parameter}.png",
        close_figures,
    )
    return fig, axes


def analyse_scenario(
    inputs,
    data_folder,
    save_folder: Path,
    run_animation: bool = False,
    close_figures: bool = True,
) -> CalculationBookkeeping:

    calculation = run_calculation(
        inputs,
        save_folder,
        run_animation=run_animation,
    )
    save_calculation_series(calculation, save_folder)

    observations = load_observations(data_folder)

    plot_calculation_results(
        calculation,
        observations,
        save_folder,
        close_figures=close_figures,
    )

    logging.info("Completed calculation for %s", inputs.soil_code)
    if not close_figures:
        plt.show()
    return calculation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--animation",
        action="store_true",
        help="Generate the potentially time-consuming simulation animation",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    base_path = Path(__file__).resolve().parent
    data_path = base_path.parent / "data"
    save_folder = base_path.parent / "results"
    Path(save_folder).mkdir(parents=True, exist_ok=True)

    input_parameters: dict[str, Any] = {
        "soil_code": "O05",
        "station_nr": (741, 323),
        "start_date": "2021-04-01",
        "end_date": "2026-07-01",
        "Smax_I": 0.5,
        "Smax_R": 100,
        "lam": 0.25,
        "z0": 0.0,
        "zwt": 260.0,
        "initial_flux_cm_d": 0.1,
        "q_avg_cm": 0.3,
    }
    # TO DO: recharge data beter herleidbaar maken
    input_parameters["recharge"] = load_recharge(input_parameters)
    base_inputs = CalculationInputs(**input_parameters)

    model_locations: list[ModelLocation] = [
        {
            "zwt": 260.0,
            "model_width": 11.0,
            "name": "binnenteen",
            "color": "tab:blue",
        },
        {
            "zwt": 480.0,
            "model_width": 15.0,
            "name": "binnentalud",
            "color": "tab:orange",
        },
        {
            "zwt": 750.0,
            "model_width": 5.0,
            "name": "kruin",
            "color": "tab:green",
        },
    ]
    observations = load_observations(data_path)

    if 0:
        run_scenario_variation(
            base_inputs,
            "q_avg_cm",
            [0.1, 0.3, 0.5, 1.0],
            model_locations,
            observations,
            save_folder,
            run_animation=args.animation,
        )
        run_scenario_variation(
            base_inputs,
            "soil_code",
            ["O02", "O03", "O04", "O05"],
            model_locations,
            observations,
            save_folder,
            run_animation=args.animation,
        )
    recharge_variation_inputs = replace(
        base_inputs,
        soil_code="O03",
        q_avg_cm=0.3,
    )

    spike_dates = pd.date_range(
        start=pd.Timestamp(
            year=base_inputs.recharge.index.year.min()+1, month=1, day=1),
        end=pd.Timestamp(
            year=base_inputs.recharge.index.year.max(), month=1, day=1),
        freq="YS",
    )
    recharge_variations: dict[str, pd.DataFrame] = {
        "normal": base_inputs.recharge.copy(),
        "spike_40_mm_d": _make_recharge_scenario(
            base_inputs.recharge,
            "spike_40_mm_d",
            spike_dates=spike_dates,
        ),
    }
    fig, axes = run_scenario_variation(
        recharge_variation_inputs,
        "recharge",
        recharge_variations,
        model_locations,
        observations,
        save_folder,
        run_animation=args.animation,
        spike_dates=spike_dates,
    )
    td = 14
    for ax in axes[:1+1]:
        for spike_date in spike_dates:
            ax.axvline(spike_date+pd.Timedelta(days=td),
                       color="darkgreen", linestyle="--", alpha=0.7, lw=1.2, zorder=10)
    fig.savefig(save_folder / f"recharge_scenario_variation_td{td}d.png")
    plt.show()
    plt.close("all")
