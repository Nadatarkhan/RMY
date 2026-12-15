"""Cold-spell detection: thresholds, the paper's GNN, and EVT (paper Section 2.3).

Ported from the canonical notebook, section "1.2 Cold spells", with the
notebook's rolling z-score stand-in for the 'gnn' method replaced by the GNN
in rmy.gnn, and EVT using a POT threshold selected on all AMYs pooled
(rmy.evt). Events from all methods are pooled and overlaps resolved.
Importing this module has no side effects; call `run_full_pipeline_cold`.

There is no upper limit on event length (`max_duration=None`). The
notebook dropped runs longer than 21 days entirely (review note item 1).
"""
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .seasons import season_plan_for_epw
from .evt import select_pot_threshold
from .gnn import GNNConfig, detect_gnn_anomalies, gnn_flags_for
from .heatwaves import exceedance_severity
from .utils import event_dates, event_spans, list_amys, list_epws, read_epw_raw, report_runner_up, without_positions


# Fixed Tmin threshold (C) of the 'temperature' method. It is lowered to the
# site's own Tmin percentile where that is lower (see cold_thresholds).
FIXED_TMIN_C = -7.0


# Cold-spell rule. False (default): Tmin below the whole-year 10th percentile or
# below -7 C, all year; long cold spells are kept whole. True: the calendar-day
# rule (Tmin below the 15th percentile for that calendar day, winter plus one month
# either side), which finds shorter cold anomalies. Set True to switch back to it.
CALENDAR_RULE = False

# Mild days a cold run may continue through (whole-year rule): a gap of up to this
# many days between cold days, with cold on both sides, is part of the cold spell,
# so a month of persistent cold with a brief thaw is one event. 0 turns it off.
BRIDGE_DAYS = 2

# Half-width (days) of the calendar window for the calendar-day percentile.
CALENDAR_HALF_WINDOW = 2

# Percentile of the calendar-day Tmin threshold. The 15th (rather than ETCCDI's
# 10th) keeps the anomaly-based rule but lets the RMY carry enough cold: with the
# 10th, the selected cold spells left the RMY about as cold as the TMY.
CALENDAR_Q = 0.15


@dataclass(frozen=True)
class ColdThresholds:
    """Cold-spell thresholds from all AMY years pooled (see cold_thresholds)."""
    tmin_pct: float          # whole-year Tmin percentile; also the severity reference
    tmin_abs: float          # legacy 'temperature' method: Tmin below this
    tmin_cal: tuple = None   # calendar-day Tmin percentile, 365 values (day of year 1-365)
    season: tuple = ()       # months in which threshold-method cold days count
    cal_q: float = CALENDAR_Q  # percentile of tmin_cal

    def describe(self):
        if self.tmin_cal is not None:
            return (f'Cold thresholds (all AMY years): Tmin < calendar-day {self.cal_q * 100:.0f}th percentile '
                    f'({min(self.tmin_cal):.1f} to {max(self.tmin_cal):.1f}), +-{CALENDAR_HALF_WINDOW}-day '
                    f'window, months {list(self.season)}; severity below whole-year '
                    f'{self.tmin_pct:.1f}')
        return (f'Cold thresholds (all AMY years): percentile Tmin < {self.tmin_pct:.1f}; '
                f'temperature Tmin < {self.tmin_abs:.1f}')


def day_of_year_365(month, day):
    """Day of year on a 365-day calendar (29 February counts as 28 February)."""
    month = np.asarray(month, dtype=int)
    day = np.where((month == 2) & (np.asarray(day, dtype=int) == 29), 28, np.asarray(day, dtype=int))
    return pd.to_datetime(dict(year=2001, month=month, day=day)).dt.dayofyear.to_numpy()


def calendar_quantile(dates, values, q, half=CALENDAR_HALF_WINDOW):
    """Percentile of `values` for each calendar day, pooling +-`half` days across all years."""
    d = pd.to_datetime(pd.Series(dates))
    k = day_of_year_365(d.dt.month, d.dt.day)
    v = np.asarray(values, dtype=float)
    out = []
    for j in range(1, 366):
        window = [(j - 1 + o) % 365 + 1 for o in range(-half, half + 1)]
        out.append(float(np.nanquantile(v[np.isin(k, window)], q)))
    return tuple(out)


def cold_season(winter_months):
    """Months in which cold spells are sought: winter plus one month either side.

    All twelve months where the site has no winter (equatorial sites).
    """
    ms = set(winter_months or ())
    if not ms or len(ms) >= 12:
        return tuple(range(1, 13))
    ms |= {(m - 2) % 12 + 1 for m in ms} | {m % 12 + 1 for m in ms}
    return tuple(sorted(ms))


def cold_thresholds(pooled, tmin_q=0.1, fixed_tmin=FIXED_TMIN_C, winter_months=None, calendar=None,
                    cal_q=CALENDAR_Q):
    """Thresholds from the daily Tmin of all AMY years together.

    Default (calendar=False, set by CALENDAR_RULE): a cold day has Tmin below
    the whole-year `tmin_q` (10th) percentile or below -7 C (lowered to that
    percentile where colder), all year. Long cold spells stay whole.

    calendar=True: a cold day has Tmin below the `cal_q` (15th)
    percentile of Tmin for that calendar day (+-2 days, all years pooled; as in
    the ETCCDI CSDI index, which uses the 10th), counted only in winter plus
    one month either side. The bar follows the seasonal cycle, so ordinary
    deep-winter nights are not events and runs end when the cold anomaly ends.
    There is no fixed floor.

    The whole-year `tmin_q` (10th) percentile is kept as the severity
    reference, so the peak year is still the one with the coldest absolute
    cold spells. cal_q=0.1 gives the stricter ETCCDI threshold.
    """
    if calendar is None:
        calendar = CALENDAR_RULE
    tmin_pct = float(pooled['Tmin (oC)'].quantile(tmin_q))
    if not calendar:
        return ColdThresholds(tmin_pct, min(fixed_tmin, tmin_pct))
    return ColdThresholds(tmin_pct, min(fixed_tmin, tmin_pct),
                          calendar_quantile(pooled['date'], pooled['Tmin (oC)'], cal_q),
                          cold_season(winter_months), cal_q=cal_q)


# === DAILY AGGREGATION ===
def calculate_daily_tmin_tmax_cold(epw_data):
    epw_data['temp_air'] = pd.to_numeric(epw_data['temp_air'], errors='coerce')
    epw_data['wind_speed'] = pd.to_numeric(epw_data['wind_speed'], errors='coerce')
    # File order: calendar order also in a TMY (see calculate_daily_tmin_tmax).
    daily = epw_data.groupby(['year', 'month', 'day'], sort=False).agg({
        'temp_air': ['min', 'max'],
        'wind_speed': 'mean'
    }).reset_index()
    daily.columns = ['YEAR', 'MONTH', 'DAY', 'Tmin (oC)', 'Tmax (oC)', 'Wind Speed (m/s)']
    return daily


# === DETECTION METHOD ===
def identify_cold_spells(df, method='ensemble', tmin_thres=FIXED_TMIN_C, max_duration=None,
                         winter_months=(12, 1, 2), gnn_flags=None, thresholds=None,
                         bridge_days=BRIDGE_DAYS):
    """Flag cold-spell runs of at least 3 days.

    For the threshold methods ('temperature', 'percentile', 'ensemble') under
    the whole-year rule, mild gaps of up to `bridge_days` days with cold days on
    both sides are part of the run (see BRIDGE_DAYS).

    Methods: 'temperature' (Tmin below `tmin_thres`), 'percentile' (Tmin
    below the file's 10th percentile), 'ensemble' (either), and 'gnn' (days
    in `gnn_flags`, a boolean array aligned with `df`, from rmy.gnn). The
    'gnn' method is limited to `winter_months` (all 12 months at equatorial
    sites; see rmy.seasons). With `thresholds` (ColdThresholds from all AMY
    years) its values replace `tmin_thres` and the file's own percentile.
    """
    if (thresholds is not None and thresholds.tmin_cal is not None
            and method in ('temperature', 'percentile', 'ensemble')):
        cal = np.asarray(thresholds.tmin_cal)[day_of_year_365(df['MONTH'], df['DAY']) - 1]
        condition = (df['Tmin (oC)'] < cal) & df['MONTH'].isin(list(thresholds.season))
        method = 'calendar'
    elif thresholds is not None:
        t_abs, t_pct = thresholds.tmin_abs, thresholds.tmin_pct
    else:
        t_abs, t_pct = tmin_thres, df['Tmin (oC)'].quantile(0.1)
    if method == 'calendar':
        pass
    elif method == 'temperature':
        condition = df['Tmin (oC)'] < t_abs
    elif method == 'percentile':
        condition = df['Tmin (oC)'] < t_pct
    elif method == 'ensemble':
        condition = (df['Tmin (oC)'] < t_abs) | (df['Tmin (oC)'] < t_pct)
    elif method == 'gnn':
        if gnn_flags is None:
            return pd.DataFrame(columns=['Start', 'End'])
        condition = pd.Series(gnn_flags, index=df.index) & df['MONTH'].isin(list(winter_months))
    else:
        raise ValueError("Invalid method")

    if bridge_days and method in ('temperature', 'percentile', 'ensemble'):
        condition = bridge_gaps(condition, bridge_days)

    spells = []
    grouped = condition.groupby((condition != condition.shift()).cumsum()).cumsum()
    for start in grouped[grouped == 1].index:
        end = start
        while end + 1 < len(grouped) and grouped[end + 1] > 0:
            end += 1
        duration = end - start + 1
        if duration >= 3 and (max_duration is None or duration <= max_duration):
            spells.append((start, end))

    return pd.DataFrame(spells, columns=['Start', 'End']) if spells else pd.DataFrame(columns=['Start', 'End'])


def bridge_gaps(condition, max_gap):
    """Set runs of up to `max_gap` False values to True when True lies on both sides."""
    c = np.asarray(condition, dtype=bool).copy()
    n, i = len(c), 0
    while i < n:
        if c[i]:
            i += 1
            continue
        j = i
        while j < n and not c[j]:
            j += 1
        if i > 0 and j < n and j - i <= max_gap:
            c[i:j] = True
        i = j
    return pd.Series(c, index=condition.index)


def identify_evt_cold_extremes(df, evt=None, min_duration=3):
    """
    EVT-POT cold spells (paper Section 2.2.3): runs of at least
    `min_duration` days with Tmin below the POT threshold.

    `evt` is a rmy.evt.POTThreshold, normally selected on all AMYs pooled.
    Without it, the threshold is selected on this file alone.
    """
    if df.empty:
        return pd.DataFrame(columns=['Start', 'End'])
    dates = pd.to_datetime(dict(year=df['YEAR'], month=df['MONTH'], day=df['DAY']), errors='coerce')
    if evt is None:
        evt = select_pot_threshold(df['Tmin (oC)'], dates, tail='lower')
        if evt is None:
            return pd.DataFrame(columns=['Start', 'End'])
    condition = pd.Series(evt.flags(df['Tmin (oC)']), index=df.index)
    runs = condition.reset_index(drop=True)
    groups = (runs != runs.shift()).cumsum()
    spells = [(idx[0], idx[-1]) for _, idx in runs.groupby(groups).groups.items()
              if runs.iloc[idx[0]] and len(idx) >= min_duration]
    return pd.DataFrame(spells, columns=['Start', 'End']) if spells else pd.DataFrame(columns=['Start', 'End'])


def pooled_daily_cold(epw_paths):
    """Daily Tmin for all files, with dates, for the pooled EVT threshold."""
    frames = [calculate_daily_tmin_tmax_cold(read_epw_raw(p)) for p in epw_paths]
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    d['date'] = pd.to_datetime(dict(year=d['YEAR'], month=d['MONTH'], day=d['DAY']), errors='coerce')
    return d.dropna(subset=['date'])


# === EVENT + STATS ===
def calculate_coldspell_stats(events_df, base_df):
    stats, events = {}, []
    for _, row in events_df.iterrows():
        s_idx, e_idx = row['Start'], row['End']
        period = base_df.iloc[s_idx:e_idx + 1]
        year = int(period.iloc[0]['YEAR'])
        duration = e_idx - s_idx + 1
        avg_tmin = round(period['Tmin (oC)'].mean(), 1)
        std_tmin = round(period['Tmin (oC)'].std(), 1)
        min_tmin = round(period['Tmin (oC)'].min(), 1)
        avg_ws = round(period['Wind Speed (m/s)'].mean(), 1)
        begin_date, end_date, source_years = event_dates(period)
        events.append({
            'begin_date': begin_date,
            'end_date': end_date,
            'duration': duration,
            'avg_tmin': avg_tmin,
            'std_tmin': std_tmin,
            'min_tmin': min_tmin,
            'avg_wind_speed': avg_ws,
            'year': year,
            'source_years': source_years,
            '_day0': int(s_idx),
            '_day1': int(e_idx),
        })
        if year not in stats:
            stats[year] = {'cwn': 0, 'cwf': 0, 'cwd': 0, 'cwdm': [], 'cwaa': np.inf, 'avg_wind_speed': [], 'tmin_all': []}
        stats[year]['cwn'] += 1
        stats[year]['cwf'] += duration
        stats[year]['cwd'] = max(stats[year]['cwd'], duration)
        stats[year]['cwdm'].append(duration)
        # accumulate all Tmin values across all cold-spell days for the year
        stats[year]['tmin_all'].extend(period['Tmin (oC)'].tolist())
        stats[year]['avg_wind_speed'].append(avg_ws)
    for y in stats:
        stats[y]['cwdm'] = np.mean(stats[y]['cwdm'])
        stats[y]['avg_wind_speed'] = np.mean(stats[y]['avg_wind_speed'])
        # cwaa = average Tmin across all cold-spell days in the year
        stats[y]['cwaa'] = float(np.mean(stats[y]['tmin_all'])) if stats[y].get('tmin_all') else np.nan
        # remove temp list to avoid adding a new column
        stats[y].pop('tmin_all', None)
    stats_df = pd.DataFrame.from_dict(stats, orient='index').reset_index().rename(columns={'index': 'year'})
    # keep severity column as-is (negative), selection will use positive scoring later
    stats_df['severity'] = stats_df['cwf'] * stats_df['cwaa']
    events_df_final = pd.DataFrame(events).sort_values(by='_day0')
    return stats_df, events_df_final


def resolve_strict_overlaps_cold(events_df):
    """
    Remove strictly-overlapping cold-spell events.
    Keep the longer event; tie-breakers: colder event (lower min_tmin/avg_tmin/avg_wind_chill), then earlier start.
    Expects columns: begin_date, end_date, duration, and ideally min_tmin (or avg_tmin / avg_wind_chill).
    """
    if events_df is None or events_df.empty or 'begin_date' not in events_df.columns or 'end_date' not in events_df.columns:
        return events_df

    df = events_df.copy()
    df['begin_dt'], df['end_dt'] = event_spans(df)
    df = df.dropna(subset=['begin_dt', 'end_dt'])

    # Prefer colder metric if available (lower is more severe)
    if 'min_tmin' in df.columns:
        intensity_col = 'min_tmin'
        sort_cols, ascending = ['duration', intensity_col, 'begin_dt'], [False, True, True]
    elif 'avg_tmin' in df.columns:
        intensity_col = 'avg_tmin'
        sort_cols, ascending = ['duration', intensity_col, 'begin_dt'], [False, True, True]
    elif 'avg_wind_chill' in df.columns:
        intensity_col = 'avg_wind_chill'
        sort_cols, ascending = ['duration', intensity_col, 'begin_dt'], [False, True, True]
    else:
        sort_cols, ascending = ['duration', 'begin_dt'], [False, True]

    df = df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)

    selected = []
    for i, row in df.iterrows():
        keep = True
        for j in selected:
            s = df.loc[j]
            # strict overlap: (a_begin < b_end) and (b_begin < a_end)
            if (row['begin_dt'] < s['end_dt']) and (s['begin_dt'] < row['end_dt']):
                keep = False
                break
        if keep:
            selected.append(i)

    out = df.loc[selected].copy()
    out = out.sort_values('begin_dt').reset_index(drop=True)
    return out.drop(columns=['begin_dt', 'end_dt'], errors='ignore')


# === PROCESS FILE ===
def process_file_cold(epw_path, methods=('ensemble', 'gnn', 'evt'), winter_months=(12, 1, 2),
                      gnn_daily=None, evt=None, thresholds=None):
    try:
        epw_df = read_epw_raw(epw_path)
    except Exception as e:
        print(f" Could not read EPW file {epw_path}: {e}")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    daily_df = calculate_daily_tmin_tmax_cold(epw_df)
    daily_df = daily_df[(daily_df["Tmin (oC)"] != -9999) & (daily_df["Tmax (oC)"] != -9999)]

    if daily_df.empty:
        print(f" No valid daily data in {epw_path}. Skipping.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    combined_events = []
    all_stats = []

    for method in methods:
        try:
            if method == 'evt':
                events_df = identify_evt_cold_extremes(daily_df.copy(), evt=evt)
            else:
                flags = (gnn_flags_for(daily_df, gnn_daily, 'cold')
                         if method == 'gnn' and gnn_daily is not None else None)
                events_df = identify_cold_spells(daily_df.copy(), method=method,
                                                 winter_months=winter_months,
                                                 gnn_flags=flags, thresholds=thresholds)

            if events_df.empty:
                continue

            stats_df, events_full = calculate_coldspell_stats(events_df, daily_df.copy())
            combined_events.append(events_full)
            all_stats.append(stats_df)

        except Exception as e:
            print(f" Error in method '{method}' for {epw_path}: {e}")

    if not combined_events or not all_stats:
        print(f" No cold spells detected using any method in {epw_path}.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    all_events_df = pd.concat(combined_events).drop_duplicates().sort_values('_day0').reset_index(drop=True)

    # Resolve overlaps within this file's combined events
    if not all_events_df.empty and 'end_date' in all_events_df.columns:
        all_events_df = resolve_strict_overlaps_cold(all_events_df)

    all_stats_df = pd.concat(all_stats).groupby('year').agg({
        'cwn': 'sum',
        'cwf': 'sum',
        'cwd': 'max',
        'cwdm': 'mean',
        'cwaa': 'min',  # placeholder aggregation; selection uses score below
        'avg_wind_speed': 'mean',
        'severity': 'min'
    }).reset_index()

    if all_stats_df.empty:
        print(f" Cold spell stats were empty after aggregation in {epw_path}.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Robust peak-year selector even when cwaa is positive
    K = all_stats_df['cwaa'].max()
    _score = all_stats_df['cwf'] * (K - all_stats_df['cwaa'])
    peak_year = int(all_stats_df.loc[_score.idxmax(), 'year'])
    peak_events = all_events_df[all_events_df['year'] == peak_year]
    peak_stats = all_stats_df[all_stats_df['year'] == peak_year]

    return all_stats_df, all_events_df, peak_stats, peak_events


# === SAVE OUTPUTS ===
def save_final_outputs_cold_safe(output_dir, base_stats, base_events, all_stats, all_events, peak_stats, peak_events):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    def safe_save(df, filename):
        path = Path(output_dir) / filename
        if df is not None and not df.empty:
            without_positions(df).to_csv(path, index=False)
        else:
            print(f" Skipped empty file: {path}")

    safe_save(base_events, "coldspells_events_base.csv")
    safe_save(base_stats, "coldspells_stats_base.csv")
    safe_save(all_events, "coldspells_events.csv")
    safe_save(all_stats, "coldspells_stats.csv")
    safe_save(peak_events, "coldspells_events_peak.csv")
    safe_save(peak_stats, "coldspells_stats_peak.csv")


# === MAIN DRIVER ===
def run_full_pipeline_cold(epw_dir, base_dir, output_dir, winter_months=None, use_gnn=True,
                           gnn_config=None):
    """Detect cold spells in every AMY in `epw_dir` and in the base TMY.

    Writes up to six CSVs to `output_dir` (empty tables are skipped):
    events and stats for the base file, for all AMY years, and for the
    peak-severity year.

    `winter_months` defaults to the local winter derived from the base EPW's
    latitude (DJF north, JJA south, all months near the equator).
    """
    print(f" Starting cold spell detection on EPWs in {epw_dir}")

    base_files = sorted(f for f in os.listdir(base_dir) if f.endswith('.epw'))
    if not base_files:
        raise FileNotFoundError("No base EPW file found.")
    base_path = os.path.join(base_dir, base_files[0])
    plan = season_plan_for_epw(base_path)
    if winter_months is None:
        winter_months = plan.cold_months
        print(f" Seasons: {plan.describe()}")

    # Thresholds and EVT threshold from all AMY years pooled
    pooled = pooled_daily_cold(list_amys(epw_dir))
    if pooled.empty:
        raise ValueError(f"No usable AMY data in {epw_dir}")
    thresholds = cold_thresholds(pooled, winter_months=plan.winter_months)
    print(thresholds.describe())
    evt = select_pot_threshold(pooled['Tmin (oC)'], pooled['date'], tail='lower')
    print(evt.describe('Tmin') if evt else " EVT: no valid Tmin threshold; EVT skipped.")

    print(f" Processing base EPW file: {base_path}")
    try:
        base_stats, base_events, _, _ = process_file_cold(base_path, methods=['temperature'],
                                                          thresholds=thresholds)
    except Exception as e:
        print(f" Base file processing failed: {e}")
        base_stats, base_events = pd.DataFrame(), pd.DataFrame()

    # Train the GNN once on all AMYs (shared with heat-wave detection via a cache)
    gnn_daily = None
    if use_gnn:
        try:
            gnn_daily = detect_gnn_anomalies(list_amys(epw_dir, verbose=False), gnn_config or GNNConfig())
        except Exception as e:
            print(f" GNN failed ({e}). Continuing with thresholds and EVT only.")

    all_stats_list = []
    all_events_list = []

    for epw_file in (p.name for p in list_amys(epw_dir, verbose=False)):
        epw_path = os.path.join(epw_dir, epw_file)
        print(f" Processing file: {epw_path}")
        try:
            stats_df, events_df, _, _ = process_file_cold(epw_path, methods=['ensemble', 'gnn', 'evt'],
                                                          winter_months=winter_months,
                                                          gnn_daily=gnn_daily, evt=evt,
                                                          thresholds=thresholds)
            if not stats_df.empty:
                all_stats_list.append(stats_df)
            if not events_df.empty:
                all_events_list.append(events_df)
        except Exception as e:
            print(f" Failed on {epw_file}: {e}")

    epw_stats = pd.concat(all_stats_list, ignore_index=True) if all_stats_list else pd.DataFrame()
    epw_events = pd.concat(all_events_list, ignore_index=True) if all_events_list else pd.DataFrame()

    if not epw_stats.empty:
        if not epw_events.empty:
            # De-dup, sort, and resolve overlaps PER YEAR
            ev = epw_events.drop_duplicates(subset=[
                'begin_date', 'end_date', 'duration', 'avg_tmin', 'min_tmin', 'avg_wind_speed'
            ]).copy()
            ev['begin_dt'] = pd.to_datetime(ev['begin_date'], format='%d/%m/%Y', errors='coerce')
            ev = ev.sort_values(['year', 'begin_dt']).drop(columns='begin_dt')

            ev_resolved = (
                ev.groupby('year', group_keys=False)
                  .apply(lambda g: resolve_strict_overlaps_cold(g).assign(year=g.name), include_groups=False)
                  .reset_index(drop=True)
            )

            # Recompute per-year stats FROM resolved events
            # cwaa = weighted average of avg_tmin across all cold-spell days in the year
            grp = ev_resolved.groupby('year')
            cwn = grp['duration'].size().rename('cwn')
            cwf = grp['duration'].sum().rename('cwf')
            cwd = grp['duration'].max().rename('cwd')
            cwdm = grp['duration'].mean().rename('cwdm')
            avg_ws = grp['avg_wind_speed'].mean().rename('avg_wind_speed')
            cwaa_series = (grp.apply(lambda g: (g['avg_tmin'] * g['duration']).sum() / g['duration'].sum(), include_groups=False)
                              .rename('cwaa'))

            epw_stats = pd.concat([cwn, cwf, cwd, cwdm, cwaa_series, avg_ws], axis=1).reset_index().sort_values('year')

            # Severity: cumulative exceedance below the percentile threshold
            # (C x days), mirroring heat waves (see heatwaves.exceedance_severity).
            epw_stats['severity'] = epw_stats['year'].map(exceedance_severity(
                ev_resolved, thresholds.tmin_pct, value_col='avg_tmin', sign=-1)).fillna(0.0)

            # Robust peak-year selector
            peak_year = int(epw_stats.loc[epw_stats['severity'].idxmax(), 'year'])
            report_runner_up(epw_stats['year'], epw_stats['severity'], 'Cold-spell')
            peak_events = ev_resolved[ev_resolved['year'] == peak_year].reset_index(drop=True)

            print("\n Severity scores across all years:")
            for _, row in epw_stats[['year', 'severity']].iterrows():
                print(f"   - Year {int(row['year'])}: Severity = {row['severity']:.2f}")

            print("\n Ensemble method run complete.")
            print(f" Peak severity year identified: {peak_year}")

            print("\n Event Stats for Peak Year:")
            # Peak stats computed consistently with the cwaa definition (weighted avg Tmin)
            _cwf = int(peak_events['duration'].sum()) if not peak_events.empty else 0
            _cwn = int(len(peak_events)) if not peak_events.empty else 0
            _cwd = int(peak_events['duration'].max()) if not peak_events.empty else 0
            _cwdm = float(peak_events['duration'].mean()) if not peak_events.empty else np.nan
            _cwaa = float((peak_events['avg_tmin'] * peak_events['duration']).sum() / peak_events['duration'].sum()) if not peak_events.empty else np.nan
            _avg_ws = float(peak_events['avg_wind_speed'].mean()) if not peak_events.empty else np.nan
            _sev = float(epw_stats.loc[epw_stats['year'] == peak_year, 'severity'].iloc[0])

            peak_stats = pd.DataFrame([{
                'year': peak_year,
                'cwn': _cwn,
                'cwf': _cwf,
                'cwd': _cwd,
                'cwdm': _cwdm,
                'cwaa': _cwaa,
                'avg_wind_speed': _avg_ws,
                'severity': _sev
            }])
            for col in ['cwn', 'cwf', 'cwd', 'cwdm', 'cwaa', 'severity']:
                val = peak_stats.iloc[0][col]
                try:
                    print(f"   - {col}: {val:.2f}")
                except Exception:
                    print(f"   - {col}: {val}")
            print()
        else:
            print(" No cold spells detected in EPWs.")
            peak_stats = pd.DataFrame()
            peak_events = pd.DataFrame()

    else:
        print(" No cold spells detected in EPWs.")
        peak_stats = pd.DataFrame()
        peak_events = pd.DataFrame()

    save_final_outputs_cold_safe(output_dir, base_stats, base_events, epw_stats, epw_events, peak_stats, peak_events)
    print("✅ Saved all 6 cold spell output CSVs.")
