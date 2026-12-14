"""Black-Scholes-Merton Greek calculations."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isclose, sqrt

from scipy.stats import norm

from black_scholes_options_lab.exceptions import InvalidOptionInputError
from black_scholes_options_lab.pricing import OptionType, d1_d2, validate_inputs


@dataclass(frozen=True)
class Greeks:
    """Core first- and second-order option sensitivities."""

    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float

    @property
    def theta_per_day(self) -> float:
        return self.theta / 365

    @property
    def vega_per_percent(self) -> float:
        return self.vega / 100

    @property
    def rho_per_percent(self) -> float:
        return self.rho / 100


def calculate_greeks(
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    volatility: float,
    option_type: OptionType,
    dividend_yield: float = 0.0,
) -> Greeks:
    """Calculate Black-Scholes-Merton Greeks.

    Theta is returned per year. Vega and rho are returned for a 1.00 absolute
    move in volatility/rates; convenience properties expose per-1% values.
    """

    if option_type not in {"call", "put"}:
        raise InvalidOptionInputError("option_type must be 'call' or 'put'.")
    validate_inputs(
        spot, strike, time_to_expiry, volatility, risk_free_rate, dividend_yield
    )
    if time_to_expiry == 0 or volatility == 0:
        # Differentiate the deterministic payoff away from its exercise kink.
        prepaid = spot * exp(-dividend_yield * time_to_expiry)
        bond = strike * exp(-risk_free_rate * time_to_expiry)
        if isclose(prepaid, bond, rel_tol=1e-14):
            return Greeks(*(float("nan"),) * 5)
        sign = 1 if option_type == "call" else -1
        active = sign if sign * (prepaid - bond) > 0 else 0
        return Greeks(
            delta=active * prepaid / spot,
            gamma=0.0,
            theta=active * (dividend_yield * prepaid - risk_free_rate * bond),
            vega=0.0,
            rho=active * time_to_expiry * bond,
        )

    d1, d2 = d1_d2(
        spot, strike, time_to_expiry, risk_free_rate, volatility, dividend_yield
    )
    discounted_spot_factor = exp(-dividend_yield * time_to_expiry)
    discounted_strike_factor = exp(-risk_free_rate * time_to_expiry)
    density = norm.pdf(d1)

    gamma = (
        discounted_spot_factor * density / (spot * volatility * sqrt(time_to_expiry))
    )
    vega = spot * discounted_spot_factor * density * sqrt(time_to_expiry)

    common_theta = -(
        spot
        * discounted_spot_factor
        * density
        * volatility
        / (2 * sqrt(time_to_expiry))
    )

    if option_type == "call":
        delta = discounted_spot_factor * norm.cdf(d1)
        theta = (
            common_theta
            - risk_free_rate * strike * discounted_strike_factor * norm.cdf(d2)
            + dividend_yield * spot * discounted_spot_factor * norm.cdf(d1)
        )
        rho = strike * time_to_expiry * discounted_strike_factor * norm.cdf(d2)
    else:
        delta = discounted_spot_factor * (norm.cdf(d1) - 1)
        theta = (
            common_theta
            + risk_free_rate * strike * discounted_strike_factor * norm.cdf(-d2)
            - dividend_yield * spot * discounted_spot_factor * norm.cdf(-d1)
        )
        rho = -strike * time_to_expiry * discounted_strike_factor * norm.cdf(-d2)

    return Greeks(delta=delta, gamma=gamma, theta=theta, vega=vega, rho=rho)
