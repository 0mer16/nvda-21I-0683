import hashlib
import json

import pytest

from nvda.data import BarStore, data_sha256, load_csv_bars, validate_bar, validate_snapshot

GOOD = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000}


def bar(**kw):
    return {**GOOD, **kw}


def test_good_bar_valid():
    assert validate_bar(GOOD) == []


@pytest.mark.parametrize("override,reason", [
    ({"close": None}, "missing_close"),
    ({"open": float("nan")}, "non_finite_open"),
    ({"high": "abc"}, "non_finite_high"),
    ({"low": -1.0}, "non_positive_low"),
    ({"volume": -5}, "negative_volume"),
    ({"volume": 10.5}, "fractional_volume"),
    ({"low": 125.0}, "low_above_open_or_close"),
    ({"high": 122.0}, "high_below_open_or_close"),
    ({"date": "2025-02-30"}, "invalid_date"),
    ({"date": "06/03/2025"}, "bad_date_format"),
])
def test_invalid_bars_detected(override, reason):
    assert reason in validate_bar(bar(**override))


def test_missing_field_detected():
    b = dict(GOOD); del b["volume"]
    assert "missing_volume" in validate_bar(b)


def test_zero_volume_and_large_move_are_valid():
    assert validate_bar(bar(volume=0)) == []
    assert validate_bar(bar(open=100.0, low=99.0, high=131.0, close=130.0)) == []  # +30% day is real, not invalid


def test_future_dated_row_rejected():
    assert "date_after_as_of" in validate_bar(bar(date="2025-03-07"), as_of="2025-03-06")


def test_identical_duplicate_collapsed_conflicting_rejected():
    rep = validate_snapshot([GOOD, dict(GOOD)])
    assert len(rep.valid) == 1 and rep.duplicate_dates == ["2025-03-06"]
    rep = validate_snapshot([GOOD, bar(close=122.0)])
    assert rep.valid == [] and rep.conflicting_dates == ["2025-03-06"]


def test_out_of_order_flagged_and_sorted():
    a, b = bar(date="2025-03-07"), GOOD
    rep = validate_snapshot([a, b])
    assert rep.out_of_order and [x["date"] for x in rep.valid] == ["2025-03-06", "2025-03-07"]


def test_calendar_gap_warning():
    rep = validate_snapshot([GOOD, bar(date="2025-03-20")])
    assert rep.calendar_gaps and rep.reason_counts()["calendar_gap"] == 1


def test_canonical_hash_matches_reference():
    bars = [bar(date="2025-03-07"), GOOD]
    ref = json.dumps(sorted(bars, key=lambda b: b["date"]), sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False)
    h = data_sha256(bars)
    assert h == hashlib.sha256(ref.encode()).hexdigest() and len(h) == 64 and h == h.lower()
    assert data_sha256([bar(close=float("nan"))]) is None  # cannot serialise => null only for INVALID_DATA


def test_store_repair_overwrites_but_invalid_never_does(tmp_path):
    st = BarStore(tmp_path / "s.json")
    st.merge([GOOD])
    rep = validate_snapshot([bar(close=None)])  # later malformed version of the same date
    st.merge(rep.valid)
    assert st.get("2025-03-06")["close"] == 123.0
    st.merge(validate_snapshot([bar(close=123.5, high=124.0)]).valid)  # valid repair wins
    assert st.get("2025-03-06")["close"] == 123.5
    assert BarStore(tmp_path / "s.json").get("2025-03-06")["close"] == 123.5  # persisted


def test_dev_dataset_clean(dev_bars):
    assert len(dev_bars) == 1259 and dev_bars[0]["date"] == "2013-02-08" and dev_bars[-1]["date"] == "2018-02-07"


def test_loader_accepts_multi_ticker_format(tmp_path):
    p = tmp_path / "all.csv"
    p.write_text("date,open,high,low,close,volume,Name\n2013-02-08,1,2,0.5,1.5,10,AAL\n"
                 "2013-02-08,12.37,12.47,12.29,12.37,7677336,NVDA\n")
    bars, rep = load_csv_bars(p)
    assert len(bars) == 1 and bars[0]["close"] == 12.37
