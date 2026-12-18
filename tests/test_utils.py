import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rmy.rmy_generation import smooth_inserted_boundaries
from rmy.utils import calculate_heat_index, find_epw_by_year, safe_load_events

REPO = Path(__file__).resolve().parents[1]


def test_import_has_no_side_effects(tmp_path):
    # Run from an empty folder so nothing like /content or data/ is found.
    result = subprocess.run(
        [sys.executable, '-c', 'import rmy, rmy.visualization'],
        cwd=tmp_path, capture_output=True, text=True,
        env={'PYTHONPATH': str(REPO), 'MPLBACKEND': 'Agg'},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ''


def test_find_epw_by_year_matches_whole_number(tmp_path):
    (tmp_path / 'Boston_2010.epw').write_text('x')
    (tmp_path / 'Boston_20101.epw').write_text('x')
    assert find_epw_by_year(2010, tmp_path).name == 'Boston_2010.epw'


def test_find_epw_by_year_rejects_missing_and_ambiguous(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_epw_by_year(2010, tmp_path)
    (tmp_path / 'a_2010.epw').write_text('x')
    (tmp_path / 'b_2010.epw').write_text('x')
    with pytest.raises(FileNotFoundError):
        find_epw_by_year(2010, tmp_path)


def test_safe_load_events_missing_file_gives_empty_table(tmp_path):
    df = safe_load_events(tmp_path / 'nope.csv', ['begin_date', 'end_date'])
    assert df.empty and list(df.columns) == ['begin_date', 'end_date']


def test_safe_load_events_parses_day_first_dates(tmp_path):
    p = tmp_path / 'events.csv'
    p.write_text('begin_date,end_date,duration\n05/07/2010,08/07/2010,4\n')
    df = safe_load_events(p, [])
    assert df.loc[0, 'begin_date'] == pd.Timestamp(2010, 7, 5)


def test_heat_index_simple_branch():
    # 77 F, 50 % RH: 0.5 * (77 + 61 + 10.8 + 4.7) = 76.75 F = 24.86 C (< 80 F).
    assert calculate_heat_index(25.0, 50.0).iloc[0] == pytest.approx(24.86, abs=0.01)


def test_heat_index_rothfusz_branch_matches_nws_table():
    # NWS heat index table: 86 F at 60 % RH reads 91 F (32.8 C).
    assert calculate_heat_index(30.0, 60.0).iloc[0] == pytest.approx(32.8, abs=0.2)


def test_smoothing_blends_shoulders_and_keeps_inserted_hours():
    n = 48
    df = pd.DataFrame({c: np.zeros(n) for c in
                       ['temp_air', 'temp_dew', 'relative_humidity',
                        'atmospheric_pressure', 'wind_speed']})
    protected = np.zeros(n, dtype=bool)
    protected[20:28] = True
    df.loc[20:27, 'temp_air'] = 16.0
    out, n_smoothed = smooth_inserted_boundaries(df.copy(), protected, hours=4)

    assert n_smoothed == 8
    assert (out.loc[20:27, 'temp_air'] == 16.0).all()      # inserted hours untouched
    # Left shoulder is a straight line from hour 15 (0) to hour 20 (16).
    np.testing.assert_allclose(out.loc[16:19, 'temp_air'], [3.2, 6.4, 9.6, 12.8])
    np.testing.assert_allclose(out.loc[28:31, 'temp_air'], [12.8, 9.6, 6.4, 3.2])
    assert (out.loc[:15, 'temp_air'] == 0).all() and (out.loc[32:, 'temp_air'] == 0).all()


def test_smoothing_with_base_keeps_the_tmy_shape():
    n = 48
    hours = np.arange(n)
    tmy = pd.DataFrame({c: np.zeros(n) for c in
                        ['temp_air', 'temp_dew', 'relative_humidity',
                         'atmospheric_pressure', 'wind_speed']})
    tmy['temp_air'] = 5 * np.sin(2 * np.pi * hours / 24)      # day-night cycle
    tmy['temp_dew'] = tmy['temp_air'] - 1
    df = tmy.copy()
    protected = np.zeros(n, dtype=bool)
    protected[20:28] = True
    df.loc[20:27, ['temp_air', 'temp_dew']] = 20.0             # inserted block, Td = T
    out, _ = smooth_inserted_boundaries(df.copy(), protected, hours=4, base=tmy)

    assert (out.loc[20:27, 'temp_air'] == 20.0).all()          # inserted hours untouched
    # Blended hours = TMY + an offset growing linearly from 0 (hour 15) to the step at hour 20.
    step = 20.0 - tmy.loc[20, 'temp_air']
    expected = tmy.loc[16:19, 'temp_air'] + step * np.arange(1, 5) / 5
    np.testing.assert_allclose(out.loc[16:19, 'temp_air'], expected)
    assert (out['temp_dew'] <= out['temp_air'] + 1e-9).all()   # dew point capped at dry bulb
    pd.testing.assert_frame_equal(out.loc[:15], tmy.loc[:15])   # outside the blend unchanged


def test_smoothing_with_base_uses_a_straight_line_across_a_tmy_step():
    n = 48
    tmy = pd.DataFrame({c: np.zeros(n) for c in
                        ['temp_air', 'temp_dew', 'relative_humidity',
                         'atmospheric_pressure', 'wind_speed']})
    tmy.loc[18:, 'temp_air'] = 12.0                             # the TMY's own 12 C step
    df = tmy.copy()
    protected = np.zeros(n, dtype=bool)
    protected[20:28] = True
    df.loc[20:27, 'temp_air'] = 16.0
    out, _ = smooth_inserted_boundaries(df.copy(), protected, hours=4, base=tmy)
    np.testing.assert_allclose(out.loc[16:19, 'temp_air'], [3.2, 6.4, 9.6, 12.8])


def test_safe_load_events_file_with_no_columns_gives_empty_table(tmp_path):
    # pandas writes an empty DataFrame as a file with no header at all.
    p = tmp_path / 'events.csv'
    pd.DataFrame().to_csv(p, index=False)
    df = safe_load_events(p, ['begin_date', 'end_date'])
    assert df.empty and list(df.columns) == ['begin_date', 'end_date']



def test_exceedance_severity_ranks_one_extreme_event_above_many_mild_ones():
    from rmy.heatwaves import exceedance_severity
    events = pd.DataFrame({
        'year': [2015] * 4 + [2021],
        'avg_tmax': [31.0, 31.0, 31.0, 31.0, 39.0],
        'duration': [5, 5, 5, 5, 4],
    })
    sev = exceedance_severity(events, reference=30.0)
    assert sev[2015] == pytest.approx(20.0)          # 4 events x 5 days x 1 C
    assert sev[2021] == pytest.approx(36.0)          # 4 days x 9 C
    cold = pd.DataFrame({'year': [2009, 2013], 'avg_tmin': [-10.0, -4.0], 'duration': [3, 10]})
    sev = exceedance_severity(cold, reference=-3.0, value_col='avg_tmin', sign=-1)
    assert sev[2009] == pytest.approx(21.0) and sev[2013] == pytest.approx(10.0)


def test_cool_sites_measure_heat_severity_above_their_own_hot_day_threshold():
    from rmy.heatwaves import HeatThresholds, severity_reference
    th = HeatThresholds(tmin_pct=8.0, tmax_pct=18.0, tmax_abs=30.0, warm_months=(7, 8))
    # Kodiak-like: no event reaches 30 C, so 30 C would score every year 0
    cool = pd.DataFrame({'year': [2010, 2016, 2019], 'avg_tmax': [19.0, 21.0, 24.0],
                         'duration': [8, 3, 4]})
    assert severity_reference(cool, th) == 18.0
    # one event above 30 C keeps the fixed threshold
    warm = pd.concat([cool, pd.DataFrame({'year': [2021], 'avg_tmax': [31.0], 'duration': [3]})])
    assert severity_reference(warm, th) == 30.0


def test_tmy_days_stay_in_calendar_order_and_events_name_their_source_years():
    from rmy.heatwaves import calculate_daily_tmin_tmax, calculate_event_stats
    # A TMY whose June is from 2018 and July from 2009, and an AMY-like April 2019.
    rows = []
    for year, month, days in ((2019, 4, 30), (2018, 6, 30), (2009, 7, 31)):
        for d in range(1, days + 1):
            for h in range(1, 25):
                rows.append({'year': year, 'month': month, 'day': d, 'hour': h,
                             'temp_air': 30.0, 'relative_humidity': 40.0})
    daily = calculate_daily_tmin_tmax(pd.DataFrame(rows))
    assert list(daily.MONTH.iloc[[29, 30, 59, 60]]) == [4, 6, 6, 7]     # file order, not year order
    run = pd.DataFrame({'Start': [58], 'End': [61]})                    # 29 June - 2 July
    _, events, _ = calculate_event_stats(run, daily)
    e = events.iloc[0]
    assert (e.begin_date, e.end_date, e.source_years) == ('29/06/2018', '02/07/2018', '2018, 2009')


def test_overlaps_in_a_tmy_are_found_by_day_position():
    from rmy.heatwaves import resolve_strict_overlaps
    ev = pd.DataFrame({'begin_date': ['29/06/2018', '01/07/2009'], 'end_date': ['02/07/2018', '03/07/2009'],
                       'duration': [4, 3], 'max_tmax': [40.0, 41.0], 'year': [2018, 2009],
                       '_day0': [58, 60], '_day1': [61, 62]})
    out = resolve_strict_overlaps(ev)
    assert len(out) == 1 and out.iloc[0].duration == 4


def test_sparse_amys_are_left_out_only_when_enough_years_remain(tmp_path):
    from rmy.utils import list_amys, observed_share
    def amy(year, share):
        lines = ['LOCATION,X'] + ['X'] * 4 + ['COMMENTS 1,AMY',
                 f'COMMENTS 2,NOAA; observed dry-bulb share {share:.3f}', 'DATA PERIODS,1']
        (tmp_path / f'X_{year}_AMY.epw').write_text('\n'.join(lines) + '\n')
    for y in range(2010, 2015):
        amy(y, 0.98)
    amy(2015, 0.33)
    assert observed_share(tmp_path / 'X_2015_AMY.epw') == pytest.approx(0.33)
    assert [p.name for p in list_amys(tmp_path, verbose=False)] == [f'X_{y}_AMY.epw' for y in range(2010, 2015)]
    (tmp_path / 'X_2014_AMY.epw').unlink()                # only 4 hourly years: keep all
    assert len(list_amys(tmp_path, verbose=False)) == 5


def test_blended_humidity_matches_blended_temperature_and_dew_point():
    from rmy.rmy_generation import relative_humidity
    n = 48
    tmy = pd.DataFrame({'temp_air': np.full(n, 10.0), 'temp_dew': np.full(n, 0.0),
                        'atmospheric_pressure': np.full(n, 101325.0), 'wind_speed': np.full(n, 3.0),
                        'wind_direction': np.full(n, 200.0)})
    tmy['relative_humidity'] = relative_humidity(tmy.temp_air, tmy.temp_dew)
    df = tmy.copy()
    protected = np.zeros(n, dtype=bool)
    protected[20:28] = True
    df.loc[20:27, ['temp_air', 'temp_dew']] = [30.0, 25.0]      # humid inserted block
    df.loc[20:27, 'relative_humidity'] = relative_humidity(30.0, 25.0)
    out, _ = smooth_inserted_boundaries(df.copy(), protected, hours=4, base=tmy)
    blend = list(range(16, 20)) + list(range(28, 32))
    np.testing.assert_allclose(out.loc[blend, 'relative_humidity'],
                               relative_humidity(out.loc[blend, 'temp_air'], out.loc[blend, 'temp_dew']))


def test_calm_blended_hours_get_direction_zero():
    from rmy.rmy_generation import set_calm_direction
    n = 48
    tmy = pd.DataFrame({'temp_air': np.full(n, 10.0), 'temp_dew': np.full(n, 0.0), 'relative_humidity': np.full(n, 50.0),
                        'atmospheric_pressure': np.full(n, 101325.0), 'wind_speed': np.full(n, 0.0),
                        'wind_direction': np.full(n, 270.0)})
    df = tmy.copy()
    protected = np.zeros(n, dtype=bool)
    protected[20:28] = True
    df.loc[20:27, 'wind_speed'] = 0.0
    out, _ = smooth_inserted_boundaries(df.copy(), protected, hours=4, base=tmy)
    assert (out.loc[16:19, 'wind_direction'] == 0).all() and (out.loc[28:31, 'wind_direction'] == 0).all()
    assert set_calm_direction(out) == n - 8                     # the remaining calm hours
    assert (out.wind_direction == 0).all()
