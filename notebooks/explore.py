import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import plotly.express as px

    timestamps = pd.date_range("2025-01-01", periods=365 * 24, freq="h")
    hours = np.arange(timestamps.size, dtype=float)
    rng = np.random.default_rng(42)
    return hours, np, px, rng, timestamps


@app.cell
def _(hours, np, px, rng, timestamps):
    def temperature(hours, mean, swing, rng):
        day = hours / 24.0
        seasonal = -swing * np.cos(2 * np.pi * (day - 15) / 365.25)
        diurnal = 4.0 * np.sin(2 * np.pi * ((hours % 24) - 9) / 24)  # peak at 15:00
        weather = (
            np.convolve(rng.normal(0, 2.5, hours.size), np.ones(48) / 48, mode="same")
            * 7
        )
        return mean + seasonal + diurnal + weather

    temp = temperature(hours, mean=21, swing=9, rng=rng)
    px.line(x=timestamps, y=temp, title="Temperature (°C)")
    return (temp,)


@app.cell
def _(hours, np, px, rng, temp, timestamps):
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

    load = demand(hours, temp, 30_000, rng, timestamps)
    px.scatter(x=temp, y=load, opacity=0.2, title="Demand vs temperature: the U-curve")
    return (load,)


@app.cell
def _(hours, np, px, rng, timestamps):
    def solar(hours, capacity, rng):
        hod = hours % 24
        day = hours / 24.0
        day_len = 12 + 2.5 * np.sin(
            2 * np.pi * (day - 80) / 365.25
        )  # longest ~ June 21
        sunrise = 12 - day_len / 2
        elevation = np.sin(np.pi * np.clip((hod - sunrise) / day_len, 0, 1))
        n_days = hours.size // 24 + 1
        clouds = np.clip(np.repeat(rng.beta(5, 2, n_days), 24)[: hours.size], 0.1, 1)
        return capacity * elevation * clouds

    pv = solar(hours, 34_000, rng)
    px.line(x=timestamps[: 24 * 7], y=pv[: 24 * 7], title="One week of solar")
    return (pv,)


@app.cell
def _(np):
    def wind(hours, capacity, rng):
        raw = np.convolve(rng.normal(0, 1, hours.size), np.ones(36) / 6, mode="same")
        seasonal = 1 + 0.25 * np.cos(2 * np.pi * (hours / 24.0 - 60) / 365.25)
        nightly = 1 + 0.15 * np.cos(2 * np.pi * (hours % 24) / 24)
        cf = 1 / (1 + np.exp(-(raw - 0.4)))
        return capacity * np.clip(cf * seasonal * nightly * 0.8, 0, 1)

    return (wind,)


@app.cell
def _(np):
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

    return dispatch, wholesale_price


@app.cell
def _(dispatch, hours, load, np, pv, rng, wholesale_price, wind):
    nuclear = np.full(hours.size, 5_000 * 0.92)
    hydro = 1_000 * (0.6 + 0.3 * np.sin(2 * np.pi * (hours / 24 - 100) / 365.25))
    wnd = wind(hours, 6_000, rng)

    pv_used, wnd_used, gas, curtailed = dispatch(load, pv, wnd, firm_mw=nuclear + hydro)
    price = wholesale_price(gas, curtailed, rng)
    return curtailed, gas, hydro, nuclear, price, pv_used, wnd_used


@app.cell
def _(curtailed, gas, hydro, load, nuclear, price, pv_used, wnd_used):
    supplied = nuclear + hydro + pv_used + wnd_used + gas
    {
        "min supply - demand (should be >= 0)": round((supplied - load).min(), 1),
        "curtailed hours": int((curtailed > 0).sum()),
        "negative price hours": int((price < 0).sum()),
        "price range $/MWh": (round(price.min()), round(price.max())),
    }


if __name__ == "__main__":
    app.run()
