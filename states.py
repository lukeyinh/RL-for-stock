#!/usr/bin/env python3

import typing as tt
import numpy as np

from actions import Actions
from utils import NormalizedPrices

class State:
    def __init__(self, bars_count: int, commission_perc: float, reset_on_close: bool, reward_on_close: bool = True, volumes: bool = True):
        assert bars_count > 0
        assert commission_perc >= 0.0
        self.bars_count = bars_count
        self.commission_perc = commission_perc
        self.reset_on_close = reset_on_close
        self.reward_on_close = reward_on_close
        self.volumes = volumes
        self.have_position = False
        self.open_price = 0.0
        self._prices = None
        self._offset = None # current index of time bar

    def reset(self, prices: NormalizedPrices, offset: int):
        assert offset >= self.bars_count-1
        self.have_position = False
        self.open_price = 0.0
        self._prices = prices
        self._offset = offset

    @property
    def shape(self) -> tt.Tuple[int, ...]:
        # [norm_price_distance, candle_body, upper_wick, lower_wick](, norm_volume) * bars + position_flag + rel_profit
        if self.volumes:
            return 5 * self.bars_count + 1 + 1,
        else:
            return 4 * self.bars_count + 1 + 1,

    def encode(self) -> np.ndarray:
        """
        Convert current state into numpy array.
        """
        res = np.ndarray( shape=self.shape, dtype=np.float32 )
        shift = 0
        for bar_idx in range(-self.bars_count+1, 1): # -(self.bars_count-1), ..., 0
            ofs = self._offset + bar_idx
            res[shift] = self._prices.norm_price_distance[ofs]
            shift += 1
            res[shift] = self._prices.candle_body[ofs]
            shift += 1
            res[shift] = self._prices.upper_wick[ofs]
            shift += 1
            res[shift] = self._prices.lower_wick[ofs]
            shift += 1
            if self.volumes:
                res[shift] = self._prices.norm_volume[ofs]
                shift += 1
        res[shift] = float(self.have_position)
        shift += 1
        if not self.have_position:
            res[shift] = 0.0
        else:
            res[shift] = self._cur_close() / self.open_price - 1.0 # rel_profit
        return res

    def _cur_close(self) -> float:
        """
        Return the real close price for the current bar.
        NormalizedPrices stores raw (non-relative) close values, so no
        reconstruction from `open` is needed here (unlike the old
        Prices/rel_close convention used by load_relative).
        """
        return self._prices.close[self._offset]

    def step(self, action: Actions) -> tt.Tuple[float, bool]:
        """
        Perform one step in our price, adjust offset, check for the end of prices
        and handle position change
        :param action: action to be executed
        :return: reward, done
        """
        reward = 0.0
        done = False
        close = self._cur_close()
        if action == Actions.Buy and not self.have_position:
            self.have_position = True
            self.open_price = close
            reward -= self.commission_perc
        elif action == Actions.Close and self.have_position:
            reward -= self.commission_perc
            done |= self.reset_on_close
            if self.reward_on_close:
                reward += 100.0 * (close / self.open_price - 1.0)
            self.have_position = False
            self.open_price = 0.0

        prev_session = self._prices.session_id[self._offset]
        self._offset += 1
        prev_close = close
        close = self._cur_close()
        done |= self._offset >= self._prices.close.shape[0]-1

        crossed_session = self._prices.session_id[self._offset] != prev_session
        if crossed_session:
            done = True  # end the episode cleanly at a session boundary instead of computing a return across it
        elif self.have_position and not self.reward_on_close:
            reward += 100.0 * (close / prev_close - 1.0)

        return reward, done


class State1D(State):
    """
    State with shape suitable for 1D convolution
    """
    @property
    def shape(self) -> tt.Tuple[int, ...]:
        if self.volumes:
            return 7, self.bars_count
        else:
            return 6, self.bars_count

    def encode(self) -> np.ndarray:
        res = np.zeros(shape=self.shape, dtype=np.float32)
        start = self._offset-(self.bars_count-1)
        stop = self._offset+1
        res[0] = self._prices.norm_price_distance[start:stop]
        res[1] = self._prices.candle_body[start:stop]
        res[2] = self._prices.upper_wick[start:stop]
        res[3] = self._prices.lower_wick[start:stop]
        if self.volumes:
            res[4] = self._prices.norm_volume[start:stop]
            dst = 5
        else:
            dst = 4
        if self.have_position:
            res[dst] = 1.0
            res[dst+1] = self._cur_close() / self.open_price - 1.0
        return res
