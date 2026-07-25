import numpy as np

import warnings
from typing import Iterable

from lib.ignite import PeriodEvents, EndOfEpisodeHandler, EpisodeFPSHandler, EpisodeEvents, PeriodicEvents

from ignite.engine import Engine
from ignite.metrics import RunningAverage
from ignite.contrib.handlers import tensorboard_logger as tb_logger

from dataclasses import dataclass

import os
import csv
import glob
import pathlib
import typing as tt
import datetime as dt

@dataclass
class NormalizedPrices:
    # Raw prices, kept ONLY so State._cur_close() can compute real P&L for the reward.
    # These are NOT meant to be fed into the network as observations.
    open: np.ndarray
    close: np.ndarray
    # Normalized state-space features (Method B + shape + volume Z-score)
    norm_price_distance: np.ndarray
    candle_body: np.ndarray
    upper_wick: np.ndarray
    lower_wick: np.ndarray
    norm_volume: np.ndarray
    time: np.ndarray
    date: np.ndarray
    session_id: np.ndarray  # increments whenever the gap to the previous bar exceeds max_gap_minutes


def load_normalized(csv_path: pathlib.Path | str, max_gap_minutes: float) -> NormalizedPrices:
    """
    Load a CSV produced by data_normalization.py (columns: timestamp, open, high,
    low, close, volume, norm_price_distance, candle_body, upper_wick, lower_wick,
    norm_volume) and return a NormalizedPrices object.

    `open`/`close` are kept as raw prices (needed for reward calculation only);
    the five normalized columns are what should be fed to the network as state.

    `session_id` marks contiguous runs of bars with no time gap greater than
    `max_gap_minutes` between them -- used downstream to stop episodes and
    lookback windows from silently bridging weekends/maintenance breaks/
    illiquid-hour data gaps.
    """
    if isinstance(csv_path, str):
        csv_path = pathlib.Path(csv_path)

    print("Reading", csv_path)
    o, c = [], []
    npd, cb, uw, lw, nv = [], [], [], [], []
    time_list, date_list, datetime_list = [], [], []

    with csv_path.open('rt', encoding='utf-8') as fd:
        reader = csv.reader(fd)
        headers = [col.strip() for col in next(reader)]
        idx = {name: headers.index(name) for name in (
            'timestamp', 'open', 'close', 'norm_price_distance',
            'candle_body', 'upper_wick', 'lower_wick', 'norm_volume'
        )}

        for row in reader:
            raw_ts = row[idx['timestamp']].strip()
            try:
                datetime_obj = dt.datetime.strptime(raw_ts, '%Y-%m-%d %H:%M:%S')
            except ValueError:
                datetime_obj = dt.datetime.strptime(raw_ts, '%Y-%m-%d %H:%M:%S.%f')

            o.append(float(row[idx['open']]))
            c.append(float(row[idx['close']]))
            npd.append(float(row[idx['norm_price_distance']]))
            cb.append(float(row[idx['candle_body']]))
            uw.append(float(row[idx['upper_wick']]))
            lw.append(float(row[idx['lower_wick']]))
            nv.append(float(row[idx['norm_volume']]))
            time_list.append(datetime_obj.time())
            date_list.append(datetime_obj.date())
            datetime_list.append(datetime_obj)

    print(f"Read done, got {len(o)} rows.")

    session_id = np.zeros(len(datetime_list), dtype=np.int64)
    cur_id = 0
    gap_count = 0
    for i in range(1, len(datetime_list)):
        gap = (datetime_list[i] - datetime_list[i-1]).total_seconds() / 60.0
        if gap > max_gap_minutes:
            cur_id += 1
            gap_count += 1
        session_id[i] = cur_id
    print(f"Found {gap_count} session boundaries (gap > {max_gap_minutes} min), "
          f"splitting data into {cur_id + 1} contiguous sessions.")

    return NormalizedPrices(
        open=np.array(o, dtype=np.float32),
        close=np.array(c, dtype=np.float32),
        norm_price_distance=np.array(npd, dtype=np.float32),
        candle_body=np.array(cb, dtype=np.float32),
        upper_wick=np.array(uw, dtype=np.float32),
        lower_wick=np.array(lw, dtype=np.float32),
        norm_volume=np.array(nv, dtype=np.float32),
        time=np.array(time_list, dtype=object),
        date=np.array(date_list, dtype=object),
        session_id=session_id,
    )

def price_files(dir_name: str) -> tt.List[pathlib.Path]:
    result = []
    for path in glob.glob(os.path.join(dir_name, "*.csv")):
        result.append(pathlib.Path(path))
    return result

def setup_ignite(engine: Engine, exp_source, run_name: str, logdir: str, extra_metrics: Iterable[str] = () ):
    # get rid of missing metrics warning
    warnings.simplefilter("ignore", category=UserWarning)

    handler = EndOfEpisodeHandler(exp_source, subsample_end_of_episode=100)
    handler.attach(engine)
    EpisodeFPSHandler().attach(engine)

    @engine.on(EpisodeEvents.EPISODE_COMPLETED)
    def episode_completed(trainer: Engine):
        passed = trainer.state.metrics.get('time_passed', 0)
        print("Episode %d: reward=%.0f, steps=%s, speed=%.1f f/s, elapsed=%s" % (
            trainer.state.episode, trainer.state.episode_reward,
            trainer.state.episode_steps,
            trainer.state.metrics.get('avg_fps', 0),
            dt.timedelta(seconds=int(passed))))

    tb = tb_logger.TensorboardLogger( log_dir=f"{logdir}/runs/{run_name}" )
    run_avg = RunningAverage(output_transform=lambda v: v['loss'])
    run_avg.attach(engine, "avg_loss")

    metrics = ['reward', 'steps', 'avg_reward']
    handler = tb_logger.OutputHandler( tag="episodes", metric_names=metrics )
    event = EpisodeEvents.EPISODE_COMPLETED
    tb.attach(engine, log_handler=handler, event_name=event)

    PeriodicEvents().attach(engine)
    metrics = ['avg_loss', 'avg_fps']
    metrics.extend(extra_metrics)
    handler = tb_logger.OutputHandler(
        tag="train", metric_names=metrics,
        output_transform=lambda a: a)
    event = PeriodEvents.ITERS_1000_COMPLETED
    tb.attach(engine, log_handler=handler, event_name=event)
    return tb