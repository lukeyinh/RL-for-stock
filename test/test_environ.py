#!/usr/bin/env python3
import pytest
import numpy as np

from actions import Actions
from states import State, State1D
from utils import NormalizedPrices

@pytest.fixture
def prices() -> NormalizedPrices:
    # Raw close path 2.0, 3.0, 1.0, 2.0 -- same price levels as the book's
    # relative-price fixture reconstructs to, so expected rewards match.
    close = np.array([2.0, 3.0, 1.0, 2.0], dtype=np.float32)
    open_ = np.array([1.0, 2.0, 3.0, 1.0], dtype=np.float32)
    n = len(close)
    zeros = np.zeros(n, dtype=np.float32)
    return NormalizedPrices(
        open=open_, close=close,
        norm_price_distance=zeros, candle_body=zeros,
        upper_wick=zeros, lower_wick=zeros, norm_volume=zeros,
        time=np.array([None] * n, dtype=object),
        date=np.array([None] * n, dtype=object),
        session_id=np.zeros(n, dtype=np.int64),  # all one session -- no boundary in this small fixture
    )

def test_states_basic():
    s = State(bars_count=4, commission_perc=0.0, reset_on_close=False, volumes=False)
    assert s.shape == (4 * 4 + 2, )


def test_basic1d(prices):
    s = State1D(bars_count=2, commission_perc=0.0, reset_on_close=False, volumes=True)
    assert s.shape == (7, 2)
    s.reset(prices, 1)
    d = s.encode()
    assert s.shape == d.shape


def test_reset(prices):
    s = State(bars_count=1, commission_perc=0.0, reset_on_close=False)
    s.reset(prices, offset=0)
    assert not s.have_position
    assert s._cur_close() == pytest.approx(2.0)

    r, done = s.step(Actions.Skip)
    assert s._cur_close() == pytest.approx(3.0)
    assert r == pytest.approx(0.0)
    assert not done

    r, done = s.step(Actions.Skip)
    assert s._cur_close() == pytest.approx(1.0)
    assert r == pytest.approx(0.0)
    assert not done

    r, done = s.step(Actions.Skip)
    assert s._cur_close() == pytest.approx(2.0)
    assert r == pytest.approx(0.0)
    assert done


def test_reward(prices):
    s = State(bars_count=1, commission_perc=0.0, reset_on_close=False, reward_on_close=False)
    s.reset(prices, offset=0)

    r, done = s.step(Actions.Buy)
    assert s.have_position
    assert not done
    assert r == pytest.approx(50.0)
    assert s._cur_close() == pytest.approx(3.0)

    r, done = s.step(Actions.Skip)
    assert not done
    assert r == pytest.approx(-2 / 3 * 100.0)
    assert s._cur_close() == pytest.approx(1.0)

    r, done = s.step(Actions.Skip)
    assert done
    assert r == pytest.approx(100.0)
    assert s._cur_close() == pytest.approx(2.0)


def test_commission(prices):
    # This is the one that matters: confirms commission_perc is subtracted
    # RAW, in the same percentage-point units as the price reward -- no *100.
    s = State(bars_count=1, commission_perc=1.0, reset_on_close=False, reward_on_close=False)
    s.reset(prices, offset=0)

    r, done = s.step(Actions.Buy)
    assert s.have_position
    assert not done
    assert r == pytest.approx(100.0 * (3.0 - 2.0) / 2.0 - 1.0)
    assert s._cur_close() == pytest.approx(3.0)


def test_final_reward(prices):
    s = State(bars_count=1, commission_perc=0.0, reset_on_close=False, reward_on_close=True)
    s.reset(prices, offset=0)

    r, done = s.step(Actions.Buy)
    assert s.have_position
    assert not done
    assert s._cur_close() == pytest.approx(3.0)

    r, done = s.step(Actions.Skip)
    assert not done
    assert s._cur_close() == pytest.approx(1.0)

    r, done = s.step(Actions.Close)
    assert done
    assert r == pytest.approx(-50.0)
    assert s._cur_close() == pytest.approx(2.0)