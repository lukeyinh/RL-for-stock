import typing as tt
import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec
import numpy as np

from actions import Actions
from states import State, State1D
from utils import load_normalized, NormalizedPrices, price_files

DEFAULT_BARS_COUNT = 10
DEFAULT_COMMISSION_PERC = 0.003

class StocksEnv(gym.Env):
    spec = EnvSpec("StocksEnv-v0")

    def __init__( self, 
            prices: tt.Dict[str, NormalizedPrices],
            bars_count: int = DEFAULT_BARS_COUNT,
            commission: float = DEFAULT_COMMISSION_PERC,
            reset_on_close: bool = True, 
            state_1d: bool = False,
            random_ofs_on_reset: bool = True,
            reward_on_close: bool = False, 
            volumes: bool = True ):
        self._prices = prices
        if state_1d:
            self._state = State1D(bars_count, commission, reset_on_close, reward_on_close=reward_on_close, volumes=volumes)
        else:
            self._state = State(bars_count, commission, reset_on_close, reward_on_close=reward_on_close, volumes=volumes)
        self.action_space = spaces.Discrete( n=len(Actions) )
        self.observation_space = spaces.Box( low=-np.inf, high=np.inf, shape=self._state.shape, dtype=np.float32 )
        self.random_ofs_on_reset = random_ofs_on_reset

    def reset(self, *, seed: int | None = None, options: dict[str, tt.Any] | None = None):
        # make selection of the instrument and it's offset. Then reset the state
        super().reset(seed=seed, options=options)
        self._instrument = self.np_random.choice(list(self._prices.keys()))
        prices = self._prices[self._instrument]
        bars = self._state.bars_count
        if self.random_ofs_on_reset:
            max_start = prices.close.shape[0] - bars*10
            offset = self.np_random.choice(max_start) + bars
            # avoid starting inside a lookback window that spans a session boundary
            for _ in range(50):
                if prices.session_id[offset - bars + 1] == prices.session_id[offset]:
                    break
                offset = self.np_random.choice(max_start) + bars
        else:
            offset = bars
        self._state.reset(prices, offset)
        return self._state.encode(), {}

    def step(self, action_idx: int) -> tt.Tuple[np.ndarray, float, bool, bool, dict]:
        action = Actions(action_idx)
        reward, done = self._state.step(action)
        obs = self._state.encode()
        info = { "instrument": self._instrument, "offset": self._state._offset }
        return obs, reward, done, False, info

    @classmethod
    def from_dir(cls, data_dir: str, max_gap_minutes: float, **kwargs):
        prices = {
            file: load_normalized(file, max_gap_minutes=max_gap_minutes)
            for file in price_files(data_dir)
        }
        return StocksEnv(prices, **kwargs)