import pytest

from black_scholes_options_lab.exceptions import InvalidOptionInputError
from black_scholes_options_lab.greeks import calculate_greeks


def test_known_call_greeks():
    greeks = calculate_greeks(100, 100, 1, 0.05, 0.20, "call")
    assert greeks.delta == pytest.approx(0.6368, abs=1e-4)
    assert greeks.gamma == pytest.approx(0.0188, abs=1e-4)
    assert greeks.theta == pytest.approx(-6.4140, abs=1e-4)
    assert greeks.vega == pytest.approx(37.5240, abs=1e-4)
    assert greeks.rho == pytest.approx(53.2325, abs=1e-4)


def test_known_put_greeks():
    greeks = calculate_greeks(100, 100, 1, 0.05, 0.20, "put")
    assert greeks.delta == pytest.approx(-0.3632, abs=1e-4)
    assert greeks.gamma == pytest.approx(0.0188, abs=1e-4)
    assert greeks.theta == pytest.approx(-1.6579, abs=1e-4)
    assert greeks.vega == pytest.approx(37.5240, abs=1e-4)
    assert greeks.rho == pytest.approx(-41.8905, abs=1e-4)


def test_call_and_put_greeks_have_expected_relationships():
    call = calculate_greeks(100, 100, 1, 0.05, 0.20, "call")
    put = calculate_greeks(100, 100, 1, 0.05, 0.20, "put")
    assert call.delta > 0
    assert put.delta < 0
    assert call.gamma == pytest.approx(put.gamma)
    assert call.vega == pytest.approx(put.vega)
    assert call.rho > 0
    assert put.rho < 0


def test_greek_display_units():
    greeks = calculate_greeks(100, 100, 1, 0.05, 0.20, "call")
    assert greeks.theta_per_day == pytest.approx(greeks.theta / 365)
    assert greeks.vega_per_percent == pytest.approx(greeks.vega / 100)
    assert greeks.rho_per_percent == pytest.approx(greeks.rho / 100)


def test_dividend_adjusted_delta_is_lower_for_calls():
    no_dividend = calculate_greeks(100, 100, 1, 0.05, 0.20, "call")
    dividend = calculate_greeks(100, 100, 1, 0.05, 0.20, "call", dividend_yield=0.03)
    assert dividend.delta < no_dividend.delta


def test_expiry_kink_and_in_the_money_delta():
    import math

    assert math.isnan(calculate_greeks(100, 100, 0, 0.05, 0.2, "call").delta)
    assert calculate_greeks(110, 100, 0, 0.05, 0.2, "call").delta == 1
    assert calculate_greeks(90, 100, 0, 0.05, 0.2, "put").delta == -1


def test_invalid_greek_option_type_raises():
    with pytest.raises(InvalidOptionInputError):
        calculate_greeks(100, 100, 1, 0.05, 0.20, "butterfly")


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.0, 0.24])
def test_dividend_greeks_against_repricing(kind, sigma):
    from black_scholes_options_lab.pricing import black_scholes_price

    def price(s=108.0, t=0.8, r=0.035, v=sigma):
        return black_scholes_price(s, 100, t, r, v, kind, 0.02)

    g = calculate_greeks(108, 100, 0.8, 0.035, sigma, kind, 0.02)
    h = 0.001
    assert g.delta == pytest.approx(
        (price(108 + h) - price(108 - h)) / (2 * h), abs=1e-7
    )
    assert g.gamma == pytest.approx(
        (price(108 + h) - 2 * price() + price(108 - h)) / h**2, abs=1e-7
    )
    h = 1e-5
    assert g.theta == pytest.approx(
        (price(t=0.8 - h) - price(t=0.8 + h)) / (2 * h), abs=1e-7
    )
    assert g.rho == pytest.approx(
        (price(r=0.035 + h) - price(r=0.035 - h)) / (2 * h), abs=1e-7
    )
    assert g.vega == pytest.approx(
        (price(v=sigma + h) - price(v=max(0, sigma - h))) / (2 * h if sigma else h),
        abs=1e-7,
    )


def test_forward_kink_with_roundoff():
    import math

    g = calculate_greeks(100, 100 * math.exp(0.05), 1, 0.05, 0, "call")
    assert math.isnan(g.delta)
