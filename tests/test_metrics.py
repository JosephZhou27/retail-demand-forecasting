import pytest

from retail_demand_forecasting.metrics import bias, wape, wmae

# The toy example from 7.1: three rows, and the third has a big weight.
Y = [10, 100, 20]
Y_HAT = [12, 90, 25]
W = [1, 1, 8]


def test_wmae_matches_hand_calculation() -> None:
    # errors 2, 10, 5 -> (1*2 + 1*10 + 8*5) / (1 + 1 + 8) = 52 / 10
    assert wmae(Y, Y_HAT, W) == pytest.approx(5.2)


def test_wmae_with_equal_weights_is_plain_mae() -> None:
    # (2 + 10 + 5) / 3
    assert wmae(Y, Y_HAT, [1, 1, 1]) == pytest.approx(17 / 3)


def test_wape() -> None:
    # (2 + 10 + 5) / (10 + 100 + 20) = 17 / 130
    assert wape(Y, Y_HAT) == pytest.approx(17 / 130)


def test_bias_sign() -> None:
    # sum(y_hat) = 127 < sum(y) = 130: under-forecast, so bias is negative
    assert bias(Y, Y_HAT) == pytest.approx(127 / 130 - 1)
    assert bias([10], [11]) > 0  # over-forecast -> positive


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="same shape"):
        wmae([1, 2], [1, 2, 3], [1, 1])
