import numpy as np
import pandas as pd

GENERATION_COLUMNS = ["solar_mw", "wind_mw", "hydro_mw", "nuclear_mw", "gas_mw"]

REQUIRED_COLUMNS = [
    "timestamp",
    "region",
    "temperature_c",
    "demand_mw",
    *GENERATION_COLUMNS,
    "curtailed_mw",
    "price_usd_mwh",
]

REGIONS = {
    #             base,  solar,  wind, hydro, nuclear, temp mean, temp swing
    "Sunbelt": (30_000, 34_000, 6_000, 1_000, 5_000, 21, 9),
    "Plains": (22_000, 4_000, 34_000, 500, 3_000, 12, 15),
    "Northeast": (18_000, 5_000, 3_000, 5_000, 8_000, 10, 13),
}


def temperature(hours, mean, swing, rng):
    day = hours / 24.0
    seasonal = -swing * np.cos(2 * np.pi * (day - 15) / 365.25)
    diurnal = 4.0 * np.sin(2 * np.pi * ((hours % 24) - 9) / 24)  # peak at 15:00
    weather = (
        np.convolve(rng.normal(0, 2.5, hours.size), np.ones(48) / 48, mode="same") * 7
    )
    return mean + seasonal + diurnal + weather


def demand(hours, temp, base, rng, timestamps):
    hod = hours % 24
    daily = (
        1
        + 0.12 * np.sin(2 * np.pi * (hod - 11) / 24)
        + 0.06 * np.exp(-((hod - 19) ** 2) / 6)
    )
    weekend = np.where(timestamps.day_of_week >= 5, 0.92, 1.0)
    cooling = np.clip(temp - 18, 0, None) * 0.02
    heating = np.clip(12 - temp, 0, None) * 0.012
    noise = rng.normal(0, 0.015, hours.size)
    return base * daily * weekend * (1 + cooling + heating + noise)


def solar(hours, capacity, rng):
    hod = hours % 24
    day = hours / 24.0
    day_len = 12 + 2.5 * np.sin(2 * np.pi * (day - 80) / 365.25)  # longest ~ June 21
    sunrise = 12 - day_len / 2
    elevation = np.sin(np.pi * np.clip((hod - sunrise) / day_len, 0, 1))
    n_days = hours.size // 24 + 1
    clouds = np.clip(np.repeat(rng.beta(5, 2, n_days), 24)[: hours.size], 0.1, 1)
    return capacity * elevation * clouds


def wind(hours, capacity, rng):
    raw = np.convolve(rng.normal(0, 1, hours.size), np.ones(36) / 6, mode="same")
    seasonal = 1 + 0.25 * np.cos(2 * np.pi * (hours / 24.0 - 60) / 365.25)
    nightly = 1 + 0.15 * np.cos(2 * np.pi * (hours % 24) / 24)
    cf = 1 / (1 + np.exp(-(raw - 0.4)))
    return capacity * np.clip(cf * seasonal * nightly * 0.8, 0, 1)


def dispatch(load_mw, solar_mw, wind_mw, firm_mw):
    """Merit-order dispatch: firm power and renewables first, gas fills the gap.

    Returns solar used, wind used, gas and curtailed MW (all hourly arrays).
    """
    renewables = solar_mw + wind_mw
    excess = np.clip(firm_mw + renewables - load_mw, 0, None)
    curtailed = np.minimum(excess, renewables)
    scale = np.divide(
        renewables - curtailed,
        renewables,
        out=np.ones_like(renewables),
        where=renewables > 0,
    )
    solar_used, wind_used = solar_mw * scale, wind_mw * scale
    gas = np.clip(load_mw - firm_mw - solar_used - wind_used, 0, None)
    return solar_used, wind_used, gas, curtailed


def wholesale_price(gas_mw, curtailed_mw, rng):
    """$/MWh: cheap when little gas runs, spiking near capacity, ~0 or negative when curtailing."""
    gas_util = gas_mw / gas_mw.max()
    price = 18 + 45 * gas_util + 220 * gas_util**6 + rng.normal(0, 3, gas_mw.size)
    return np.where(curtailed_mw > 0, rng.uniform(-15, 5, gas_mw.size), price)


def generate_grid_data(
    start="2025-01-01", days=365, regions=None, seed=42
) -> pd.DataFrame:
    """Generate a reproducible synthetic hourly grid dataset: one row per region per hour."""
    # Shared by every region: one calendar, one random generator.
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start, periods=days * 24, freq="h")
    hours = np.arange(timestamps.size, dtype=float)
    regions = regions or list(REGIONS)

    frames = []
    for name in regions:
        base, solar_cap, wind_cap, hydro_cap, nuclear_cap, t_mean, t_swing = REGIONS[
            name
        ]
        temp = temperature(hours, t_mean, t_swing, rng)
        load = demand(hours, temp, base, rng, timestamps)
        pv = solar(hours, solar_cap, rng)
        wnd = wind(hours, wind_cap, rng)
        nuclear = np.full(hours.size, nuclear_cap * 0.92)
        hydro = hydro_cap * (
            0.6 + 0.3 * np.sin(2 * np.pi * (hours / 24 - 100) / 365.25)
        )
        pv_used, wnd_used, gas, curtailed = dispatch(
            load, pv, wnd, firm_mw=nuclear + hydro
        )
        price = wholesale_price(gas, curtailed, rng)

        frames.append(
            pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "region": name,
                    "temperature_c": temp,
                    "demand_mw": load,
                    "solar_mw": pv_used,
                    "wind_mw": wnd_used,
                    "hydro_mw": hydro,
                    "nuclear_mw": nuclear,
                    "gas_mw": gas,
                    "curtailed_mw": curtailed,
                    "price_usd_mwh": price,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)

def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Raise ValueError if `df` is missing required columns or contains negative generation."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    negative = [c for c in [*GENERATION_COLUMNS, "demand_mw"] if (df[c] < 0).any()]
    if negative:
        raise ValueError(f"negative values in: {negative}")
    return df