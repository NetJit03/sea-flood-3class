import sys
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.s1_dates import dedupe_scenes, match_offset, pre_window, utc_and_local  # noqa: E402


def ms(y, m, d, hh, mm):
    return int(datetime(y, m, d, hh, mm, tzinfo=timezone.utc).timestamp() * 1000)


def test_descending_pass_is_next_local_day():
    # UNOSAT: Bolikhamxay image 18 Sep 2024 06:00 local -> 17 Sep 23:00 UTC in GEE
    utc, local = utc_and_local(ms(2024, 9, 17, 23, 0))
    assert utc.date() == date(2024, 9, 17)
    assert local.date() == date(2024, 9, 18)
    assert match_offset(local.date(), date(2024, 9, 18)) == 0


def test_ascending_pass_same_day():
    utc, local = utc_and_local(ms(2019, 9, 6, 11, 20))
    assert local.date() == utc.date() == date(2019, 9, 6)


def test_dedupe_two_slices_of_one_pass():
    u1, l1 = utc_and_local(ms(2019, 9, 11, 11, 10))
    u2, l2 = utc_and_local(ms(2019, 9, 11, 11, 10) + 25_000)  # next slice, 25 s later
    rows = [{"utc": u1, "local": l1, "pass": "ASCENDING", "rel_orbit": 26},
            {"utc": u2, "local": l2, "pass": "ASCENDING", "rel_orbit": 26}]
    assert len(dedupe_scenes(rows)) == 1


def test_pre_window_from_onset_excludes_flooded_days():
    lo, hi = pre_window(date(2020, 10, 22), date(2020, 10, 1), (12, 60), 60)
    assert hi == date(2020, 9, 30)          # 4 and 10 Oct (already flooding) excluded
    assert lo == date(2020, 8, 2)


def test_pre_window_fallback_without_onset():
    lo, hi = pre_window(date(2024, 9, 18), None, (12, 60), 60)
    assert (lo, hi) == (date(2024, 7, 20), date(2024, 9, 6))
