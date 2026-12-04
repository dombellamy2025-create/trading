import numpy as np
import pandas as pd

from bot.strategies.tjr import mirror, resample5, shift_down, swing_lows


def _bars(closes, start="2026-11-02 09:30", tz="America/New_York"):
    idx = pd.date_range(start, periods=len(closes), freq="1min", tz=tz)
    c = np.array(closes, float)
    return pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c, "volume": 1}, index=idx)


def test_mirror_swaps_high_and_low():
    m = mirror(_bars([10, 11]))
    assert (m["high"] == -(_bars([10, 11])["low"])).all()
    assert (m["low"] <= m["high"]).all()


def test_resample5_labels_by_close_time():
    b5 = resample5(_bars(range(10)))
    assert str(b5.index[0].time()) == "09:35:00"
    assert b5["high"].iloc[0] == 4.1 and b5["close"].iloc[1] == 9


def test_swing_low_needs_both_sides():
    sl = swing_lows(np.array([5, 4, 3, 4, 5, 2]), 2)
    assert sl[2] and not sl[5]


def test_shift_down_bos_after_swing_low():
    # 5m closes: dip to a swing low, rally, then close below that low -> bearish BOS
    closes5 = [100, 99, 98, 99, 100, 101, 97]
    one = [c for c in closes5 for _ in range(5)]
    b5 = resample5(_bars(one))
    after = b5.index[0] - pd.Timedelta(minutes=5)
    hit = shift_down(b5, after, b5.index[-1], 2)
    assert hit is not None and hit[1] == "5m BOS" and hit[0] == b5.index[-1]


def test_shift_down_none_without_break():
    b5 = resample5(_bars([c for c in [100, 101, 102, 103, 104, 105] for _ in range(5)]))
    assert shift_down(b5, b5.index[0] - pd.Timedelta(minutes=5), b5.index[-1], 2) is None
