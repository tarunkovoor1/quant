#!/usr/bin/env python3
"""
Interactive candlestick chart for a ticker's 1-minute OHLCV data.

The whole history is held in memory and the chart is served from it, so panning
and zooming keep finding data instead of running off the end of a fixed window:

  * Drag to pan, scroll to zoom, double-click to fit the whole history.
  * Draw a box with the modebar's "Box Select" tool, then press
    "Zoom to selection" to zoom into exactly that time and price range.
  * "Auto" candle size picks the finest candle that keeps the view readable, so
    zooming out to years of data stays fast (it lands on daily, weekly or
    monthly candles) and
    zooming in reveals 1-minute detail.
  * Each render loads a margin either side of what is on screen, so ordinary
    pans are served by the browser with no round trip to the server.
  * The date pickers set the starting window; after that they are just a way to
    jump somewhere specific.

Runs on either box:
  * On a trader box the data is already local, so nothing is copied.
  * On the Mac the ticker file is copied with scp from a trader box into
    ~/analytics/data/stocks/<shard>/ the first time it is charted, then the
    browser opens on the chart. On later runs the server's copy is checked over
    ssh and copied again if it is newer, so a file copied days ago does not
    hide the latest bars. If the server cannot be reached the local copy is used.

Data files live in letter-pair shards, e.g. AA -> <data-dir>/ab/AA_full_1min_adjsplit.txt.
ETFs use the same layout under ~/analytics/data/etfs, e.g. SPY -> etfs/st/. A
ticker is looked for among the stocks first, then the ETFs, locally and then on
the trader box, so ./candlechart.py SPY needs no extra option.

Treasury series names (DGS10, DGS2, DGS3MO, ...) and any name with a file in
~/analytics/data/rates are charted as a daily rate series instead, e.g. DGS10 ->
~/analytics/data/rates/DGS10_daily.txt (date,value per line), copied and kept
fresh from the trader box the same way; --rates forces this for other names.
The daily values play the part the 1-minute bars play for stocks: a weekly or
monthly candle opens at the period's first value, closes at its last, and its
high and low are the extreme values within it. With only one value per day, a
daily candle opens at the previous day's value so its body shows the day's move.

Several tickers can be charted together to study how macro moves (rates, the
index, a sector) line up with a stock: the first ticker is the primary, the rest
are secondaries. The top chart overlays all their candles, the primary in
green/red on the price scale and each secondary in its own colour, scaled to
fill the chart (hover for its prices); each ticker then gets its own candle
chart below. All charts share one time window,
candle size and session, so panning or zooming any of them moves them all.

Usage:
    ./candlechart.py AA
    ./candlechart.py AA SPY XLE DGS10   # AA overlaid with the index, a sector and rates
    ./candlechart.py SPY                # an ETF, found under data/etfs
    ./candlechart.py AA --data-dir ~/analytics/data/stocks --port 8050
    ./candlechart.py AA --remote ninan@192.168.1.96:/home/ninan/analytics/data/stocks
    ./candlechart.py AA --no-fetch      # use only the local copy; never contact the trader box
    ./candlechart.py AA --no-browser    # just print the URL
    ./candlechart.py DGS10              # a rate series; Daily/Weekly/Monthly in the dropdown

The remote defaults can also be set once via the CANDLECHART_REMOTE,
CANDLECHART_ETF_REMOTE and CANDLECHART_RATES_REMOTE env vars.

Requires: pip install dash plotly pandas
"""

import os
import re
import shlex
import string
import argparse
import subprocess
import threading
import webbrowser

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
from dash import Dash, dcc, html, Input, Output, State, ALL, ctx, no_update

DEFAULT_DATA_DIR = os.path.expanduser("~/analytics/data/stocks")
DEFAULT_REMOTE = os.environ.get(
    "CANDLECHART_REMOTE", "ninan@192.168.1.98:/home/ninan/analytics/data/stocks")
FILE_SUFFIX = "_full_1min_adjsplit.txt"
DEFAULT_ETF_DIR = os.path.expanduser("~/analytics/data/etfs")
DEFAULT_ETF_REMOTE = os.environ.get(
    "CANDLECHART_ETF_REMOTE", "ninan@192.168.1.98:/home/ninan/analytics/data/etfs")
DEFAULT_RATES_DIR = os.path.expanduser("~/analytics/data/rates")
DEFAULT_RATES_REMOTE = os.environ.get(
    "CANDLECHART_RATES_REMOTE", "ninan@192.168.1.98:/home/ninan/analytics/data/rates")
RATES_SUFFIX = "_daily.txt"
# FRED Treasury constant-maturity series: DGS1MO, DGS3MO, DGS1, DGS10, DGS30, ...
RATE_SERIES_PATTERN = re.compile(r"^DGS\d+(MO)?$")

# Candle count that fills the plot at a readable density; "Auto" aims for this
TARGET_CANDLES = 400
# Steps on the candle ladder are wide (10 min -> 30 min), so let "Auto" run a
# little over target rather than give up that much detail
TARGET_SLACK = 1.2
# Plotting more candles than this makes the browser crawl
MAX_CANDLES = 20000

# Extra span loaded either side of the visible window, as a multiple of its
# width. Pans within the margin are handled by the browser alone.
BUFFER_FACTOR = 0.6
# The visible window must stay inside this share of the loaded span, otherwise
# the server reloads around the new position.
INNER_FRACTION = 0.8
# Zoom is re-served once the visible span moves outside this band, which also
# refits the price axis to what is on screen.
SPAN_TOLERANCE = (0.7, 1.4)

AUTO = "Auto"
INTERVAL_RULES = {
    "1 min": "1min",
    "5 min": "5min",
    "10 min": "10min",
    "30 min": "30min",
    "1 hour": "1h",
    "Daily": "1D",
    "Weekly": "1W",
    "Monthly": "1M",
}
RULE_LABELS = {rule: label for label, rule in INTERVAL_RULES.items()}
# Coarsest last; "Auto" walks this in order. Daily counts as one session, a
# week as five and a month as a typical 21.
RULE_LADDER = ["1min", "5min", "10min", "30min", "1h", "1D", "1W", "1M"]
RULE_MINUTES = {"1min": 1, "5min": 5, "10min": 10, "30min": 30, "1h": 60,
                "1D": 390, "1W": 390 * 5, "1M": 390 * 21}
# Candles of a day or longer: no time of day, no overnight breaks
DAY_OR_LONGER = {"1D", "1W", "1M"}
# pandas period codes for the candles built from daily ones
PERIOD_CODES = {"1W": "W", "1M": "M"}
# Opening window for each starting candle size
DEFAULT_LOOKBACK = {"Daily": pd.DateOffset(years=1), "Weekly": pd.DateOffset(years=5),
                    "Monthly": None}


def shard_for(ticker):
    """
    Return the shard directory for a ticker: letters are paired a-b, c-d, ..., y-z.
    """
    first = ticker[0].lower()
    idx = string.ascii_lowercase.index(first)
    start = idx - (idx % 2)
    return string.ascii_lowercase[start:start + 2]


def remote_mtime(remote_path):
    """
    Modification time (epoch seconds) of a host:path file on the trader box, or
    None if the box cannot be reached or the file is not there.
    """
    host, path = remote_path.split(':', 1)
    try:
        # BatchMode so a missing key fails instead of prompting; a short timeout
        # so an unreachable box only costs a few seconds
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host,
             f"stat -c %Y {shlex.quote(path)}"],
            capture_output=True, text=True, timeout=20)
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    try:
        return int(result.stdout.strip())
    except ValueError:
        return None


def copy_from_remote(remote_path, local_path):
    """
    scp remote_path to local_path, returning True on success.

    The copy lands in a .part file that is renamed into place only once it is
    complete, so a failed copy never clobbers a good (if stale) local file.
    """
    part_path = local_path + ".part"
    # -q off so the transfer progress is visible; these files can be hundreds of MB
    result = subprocess.run(["scp", "-C", remote_path, part_path])
    if result.returncode != 0 or not os.path.exists(part_path):
        if os.path.exists(part_path):
            os.remove(part_path)
        return False
    os.replace(part_path, local_path)
    print(f"Copied {os.path.getsize(local_path) / 1e6:,.1f} MB to {local_path}")
    return True


def format_mtime(epoch):
    return datetime.fromtimestamp(epoch).strftime('%Y-%m-%d %H:%M')


def stock_paths(ticker, data_dir, remote):
    """
    Local and remote paths of a ticker's 1-minute file, inside its shard.
    """
    shard = shard_for(ticker)
    file_name = f"{ticker}{FILE_SUFFIX}"
    return (os.path.join(data_dir, shard, file_name),
            f"{remote.rstrip('/')}/{shard}/{file_name}")


def find_ticker_paths(ticker, fetch):
    """
    Local and remote paths of a ticker's 1-minute file, looking among the
    stocks first and then the ETFs.

    A local copy decides it without a network call; otherwise the trader box is
    asked which of the two it has. Falls back to the stock paths so the usual
    "not found" error names them.
    """
    candidates = [stock_paths(ticker, DEFAULT_DATA_DIR, DEFAULT_REMOTE),
                  stock_paths(ticker, DEFAULT_ETF_DIR, DEFAULT_ETF_REMOTE)]
    for local_path, remote_path in candidates:
        if os.path.exists(local_path):
            return local_path, remote_path
    if fetch:
        for local_path, remote_path in candidates:
            if remote_mtime(remote_path) is not None:
                return local_path, remote_path
    return candidates[0]


def rates_paths(series, data_dir, remote):
    """
    Local and remote paths of a daily rate series file, e.g. DGS10_daily.txt.
    """
    file_name = f"{series}{RATES_SUFFIX}"
    return os.path.join(data_dir, file_name), f"{remote.rstrip('/')}/{file_name}"


def is_rate_series(name, rates_dir):
    """
    True for names charted as a daily rate series rather than 1-minute stock data.
    """
    return bool(RATE_SERIES_PATTERN.match(name)) or \
        os.path.exists(os.path.join(rates_dir, f"{name}{RATES_SUFFIX}"))


def ensure_local_file(local_path, remote_path, fetch=True):
    """
    Return local_path, fetching it with scp from remote_path if it is missing
    or older than the copy on the trader box.
    """
    if os.path.exists(local_path):
        if not fetch:
            return local_path
        # On the trader box itself the local file is the server's file
        if os.path.realpath(local_path) == os.path.normpath(remote_path.split(':', 1)[1]):
            return local_path

        local_time = os.path.getmtime(local_path)
        server_time = remote_mtime(remote_path)
        if server_time is None:
            print(f"Could not check {remote_path} for newer data; "
                  f"using local copy from {format_mtime(local_time)}")
            return local_path
        if server_time <= local_time:
            return local_path

        print(f"Local copy ({format_mtime(local_time)}) is older than the server's "
              f"({format_mtime(server_time)}), refreshing from {remote_path}")
        if not copy_from_remote(remote_path, local_path):
            print(f"Refresh failed; using local copy from {format_mtime(local_time)}")
        return local_path

    if not fetch:
        raise SystemExit(f"{local_path} not found and --no-fetch was given")

    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    print(f"{local_path} not found, copying from {remote_path}")
    if not copy_from_remote(remote_path, local_path):
        raise SystemExit(
            f"scp of {remote_path} failed.\n"
            f"Check that the trader box is reachable (ssh {remote_path.split(':')[0]}) "
            f"and that the file exists there.\n"
            f"Use --remote to point at a different box, e.g.\n"
            f"  --remote ninan@192.168.1.96:/home/ninan/analytics/data/stocks")
    return local_path


def read_stock_file(file_path):
    """
    Read a headerless timestamp,open,high,low,close,volume file into a DataFrame
    indexed by timestamp.
    """
    df = pd.read_csv(file_path, header=None,
                     names=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.set_index('timestamp').sort_index()
    return df


def read_rates_file(file_path):
    """
    Read a date,value daily series into one-point bars (open = high = low =
    close = the day's value), the daily counterpart of 1-minute stock bars.
    Volume is left empty.
    """
    df = pd.read_csv(file_path)
    df.columns = ['timestamp', 'close']
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    # FRED marks holidays with "." in raw downloads
    df['close'] = pd.to_numeric(df['close'], errors='coerce')
    df = df.dropna().set_index('timestamp').sort_index()
    df['open'] = df['high'] = df['low'] = df['close']
    df['volume'] = float('nan')
    return df[['open', 'high', 'low', 'close', 'volume']]


def resample(df, rule, regular_hours):
    """
    Aggregate 1-minute bars into bars of the given pandas frequency rule.
    """
    if rule == "1min":
        return df

    agg = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}

    if rule in DAY_OR_LONGER:
        out = df.groupby(df.index.normalize()).agg(agg)
        if rule in PERIOD_CODES:
            # Label each week or month with its first trading day, which is
            # always a real date on the axis (a calendar start may be a weekend)
            periods = out.index.to_period(PERIOD_CODES[rule])
            first_days = out.index.to_series().groupby(periods).first()
            out = out.groupby(periods).agg(agg)
            out.index = pd.DatetimeIndex(first_days.values)
    elif rule == "1h" and regular_hours:
        # Align hourly bars to the 9:30 open instead of the top of the hour
        out = df.resample(rule, offset="30min", label='left', closed='left').agg(agg)
    else:
        out = df.resample(rule, label='left', closed='left').agg(agg)

    out = out.dropna(subset=['open'])
    if df['volume'].isna().all():
        # A series with no volume (rates) stays empty rather than summing to 0
        out['volume'] = float('nan')
    return out


class BarSource:
    """
    Serves resampled bars for arbitrary windows of a 1-minute DataFrame.

    Slicing goes through searchsorted so picking a window out of a multi-million
    row frame stays O(log n), and recently built windows are cached so panning
    back over ground already covered costs nothing.
    """

    CACHE_LIMIT = 8

    def __init__(self, df, daily=False):
        self.df = df
        self.start = df.index.min()
        self.end = df.index.max()
        # A daily series stands in for a whole session per row and has no
        # intraday candles to offer
        self.daily = daily
        self.row_minutes = RULE_MINUTES["1D"] if daily else 1
        self.ladder = [r for r in RULE_LADDER if r in DAY_OR_LONGER] if daily else RULE_LADDER
        # Share of rows inside the regular session, used to size candles without
        # having to filter the frame first
        n = len(df)
        if daily or not n:
            self.regular_ratio = 1.0
        else:
            self.regular_ratio = len(df.between_time('09:30', '15:59')) / n
        # Weekly and monthly candles aggregate the one-point bars like any other
        # source, but a one-point daily candle would be a flat dash, so daily
        # candles open at the previous day's value to show the day's move
        if daily:
            day = df.copy()
            day['open'] = df['close'].shift(1).fillna(df['close'])
            day['high'] = day[['open', 'close']].max(axis=1)
            day['low'] = day[['open', 'close']].min(axis=1)
            self.day_candles = day
        self._cache = {}

    def minute_count(self, start, end, regular_hours):
        """
        Estimated number of 1-minute bars between start and end.
        """
        lo = self.df.index.searchsorted(start, side='left')
        hi = self.df.index.searchsorted(end, side='right')
        n = max(hi - lo, 0) * self.row_minutes
        return n * self.regular_ratio if regular_hours else n

    def rule_for(self, start, end, regular_hours, target=TARGET_CANDLES):
        """
        Finest candle size that keeps the window near target candles.
        """
        minutes = self.minute_count(start, end, regular_hours)
        for rule in self.ladder:
            if minutes / RULE_MINUTES[rule] <= target * TARGET_SLACK:
                return rule
        return self.ladder[-1]

    def bars(self, start, end, rule, regular_hours):
        """
        Resampled bars for [start, end], cached by window.
        """
        key = (start.isoformat(), end.isoformat(), rule, regular_hours)
        if key in self._cache:
            return self._cache[key]

        lo = self.df.index.searchsorted(start, side='left')
        hi = self.df.index.searchsorted(end, side='right')
        frame = self.day_candles if self.daily and rule == "1D" else self.df
        window = frame.iloc[lo:hi]
        if regular_hours:
            window = window.between_time('09:30', '15:59')
        bars = resample(window, rule, regular_hours)

        if len(self._cache) >= self.CACHE_LIMIT:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = bars
        return bars


def clamp_window(source, start, end):
    """
    Keep a requested window inside the data, preserving its width where possible.
    """
    span = end - start
    if span <= pd.Timedelta(0):
        span = pd.Timedelta(days=1)
    full = source.end - source.start

    if span >= full:
        return source.start, source.end
    if start < source.start:
        start, end = source.start, source.start + span
    if end > source.end:
        start, end = source.end - span, source.end
    return max(start, source.start), min(end, source.end)


def load_window(source, vis_start, vis_end):
    """
    Widen the visible window by the buffer margin, clipped to the data bounds.

    The margin is measured in rows of data as well as in time, taking the
    wider: a margin of time alone, next to a weekend or holiday, can be all
    gap and load no bars at all, leaving nothing to pan into.
    """
    pad = (vis_end - vis_start) * BUFFER_FACTOR
    start, end = vis_start - pad, vis_end + pad

    index = source.df.index
    lo = index.searchsorted(vis_start, side='left')
    hi = index.searchsorted(vis_end, side='right')
    rows = max(int((hi - lo) * BUFFER_FACTOR), 1)
    start = min(start, index[max(lo - rows, 0)])
    end = max(end, index[min(hi + rows, len(index)) - 1])
    return max(start, source.start), min(end, source.end)


def visible_range(relayout):
    """
    Pull the new x range out of a Graph relayoutData payload.

    Returns a (start, end) pair, the string 'all' for a reset to autorange, or
    None for interactions that leave the x range alone.
    """
    if not relayout:
        return None

    if relayout.get('xaxis.autorange') or relayout.get('xaxis2.autorange'):
        return 'all'

    for axis in ('xaxis', 'xaxis2'):
        lo, hi = relayout.get(f'{axis}.range[0]'), relayout.get(f'{axis}.range[1]')
        if lo is None or hi is None:
            pair = relayout.get(f'{axis}.range')
            if pair:
                lo, hi = pair[0], pair[1]
        if lo is not None and hi is not None:
            try:
                return pd.Timestamp(lo), pd.Timestamp(hi)
            except (ValueError, TypeError):
                return None

    return None


def selection_range(selected):
    """
    Pull the box drawn with the Box Select tool out of a Graph selectedData payload.

    Returns (start, end, price_range) where price_range is None when the box was
    drawn on the volume panel, or None if there is no box.
    """
    box = (selected or {}).get('range') or {}
    xs = box.get('x') or box.get('x2')
    if not xs or len(xs) != 2:
        return None
    try:
        start, end = sorted(pd.Timestamp(x) for x in xs)
    except (ValueError, TypeError):
        return None
    if end <= start:
        return None
    ys = box.get('y')
    price_range = (min(ys), max(ys)) if ys and len(ys) == 2 else None
    return start, end, price_range


def served_by_browser(source, view, vis_start, vis_end, label, rule, regular_hours):
    """
    True when the loaded figure already covers this view, so the pan or zoom
    needs no new figure from the server.
    """
    if not view or view['label'] != label or view['regular'] != regular_hours:
        return False
    if view['rule'] != rule:
        return False

    prev_start, prev_end = pd.Timestamp(view['vis_start']), pd.Timestamp(view['vis_end'])
    prev_span = prev_end - prev_start
    if prev_span <= pd.Timedelta(0):
        return False

    # Plotly echoes the range we set when the figure is replaced; treat that as
    # unchanged so it does not bounce straight back for another render
    tol = prev_span * 0.01
    if abs(vis_start - prev_start) <= tol and abs(vis_end - prev_end) <= tol:
        return True

    ratio = (vis_end - vis_start) / prev_span
    if not SPAN_TOLERANCE[0] <= ratio <= SPAN_TOLERANCE[1]:
        return False

    load_start, load_end = pd.Timestamp(view['load_start']), pd.Timestamp(view['load_end'])
    margin = (load_end - load_start) * (1 - INNER_FRACTION) / 2
    # A side that already sits on the edge of the data cannot be extended, so it
    # counts as covered however close the view gets to it
    left_ok = vis_start >= load_start + margin or load_start <= source.start
    right_ok = vis_end <= load_end - margin or load_end >= source.end
    return left_ok and right_ok


def snap_to_bars(bars, vis_start, vis_end):
    """
    Slide a window that landed in a gap onto the nearest bars.

    Zooming or panning can leave the view sitting entirely inside an overnight
    break, a weekend or a holiday, which would draw a blank chart. Keep the
    width and move it to where the data is.
    """
    if bars.empty:
        return vis_start, vis_end

    lo = bars.index.searchsorted(vis_start, side='left')
    hi = bars.index.searchsorted(vis_end, side='right')
    if hi > lo:
        return vis_start, vis_end

    span = vis_end - vis_start
    if lo >= len(bars):
        return bars.index[-1] - span, bars.index[-1]
    return bars.index[lo], bars.index[lo] + span


def rangebreaks_for(bars, rule, regular_hours):
    """
    Hide weekends, missing trading days (holidays) and overnight hours on the x axis.
    """
    if rule in PERIOD_CODES:
        # Gaps of a few days do not matter at this scale, and listing every
        # non-candle weekday as a break would be thousands of entries
        return []

    if rule in DAY_OR_LONGER:
        breaks = [dict(bounds=["sat", "mon"])]
        if len(bars) > 0:
            trading_days = pd.DatetimeIndex(bars.index.normalize().unique())
            all_weekdays = pd.bdate_range(trading_days.min(), trading_days.max())
            holidays = all_weekdays.difference(trading_days)
            if len(holidays) > 0:
                breaks.append(dict(values=holidays.strftime('%Y-%m-%d').tolist()))
        return breaks

    # Intraday: plotly misplaces bars when breaks overlap, as a weekend, a
    # Monday holiday and the overnight hours all do around Labor Day (Sep 1-4
    # drew on top of Sep 8-11). So keep them disjoint: the overnight break
    # covers close to next open, and a day without trading loses only its
    # session hours, which together tile every gap exactly once.
    open_hour, close_hour = (9.5, 16) if regular_hours else (4, 20)
    breaks = [dict(bounds=[close_hour, open_hour], pattern="hour")]
    if len(bars) == 0:
        return breaks

    trading_days = pd.DatetimeIndex(bars.index.normalize().unique())
    first, last = trading_days.min(), trading_days.max()
    # Run a couple of weeks past the bars so weekends stay hidden when panning
    # to the edge of what is loaded
    days = pd.date_range(first - pd.Timedelta(days=14), last + pd.Timedelta(days=14), freq='D')
    inside = (days >= first) & (days <= last)
    closed = days[(days.dayofweek >= 5) | (inside & ~days.isin(trading_days))]
    if len(closed) > 0:
        starts = closed + pd.Timedelta(hours=open_hour)
        breaks.append(dict(values=starts.strftime('%Y-%m-%d %H:%M:%S').tolist(),
                           dvalue=(close_hour - open_hour) * 3600 * 1000))
    return breaks


def axis_ranges(bars, vis_start, vis_end):
    """
    Price and volume ranges fitted to the bars inside the visible window, so
    panning to a different price level does not push the candles off screen.
    """
    lo = bars.index.searchsorted(vis_start, side='left')
    hi = bars.index.searchsorted(vis_end, side='right')
    visible = bars.iloc[lo:hi]
    if visible.empty:
        visible = bars
    if visible.empty:
        return None, None

    low, high = visible['low'].min(), visible['high'].max()
    if pd.isna(low) or pd.isna(high):
        return None, None
    low, high = float(low), float(high)
    pad = (high - low) * 0.05 or max(abs(high) * 0.01, 0.01)

    volume = visible['volume'].max()
    volume = 0.0 if pd.isna(volume) else float(volume)
    return (low - pad, high + pad), (0, volume * 1.15 or 1)


def format_window(start, end, rule):
    fmt = '%Y-%m-%d' if rule in DAY_OR_LONGER else '%Y-%m-%d %H:%M'
    return f"{start.strftime(fmt)} to {end.strftime(fmt)}"


# --- Look ------------------------------------------------------------------------
# The page styling lives in assets/theme.css, which Dash serves with every page;
# these are the matching colours for what Plotly draws inside the charts.

UP_COLOR = '#16c784'
DOWN_COLOR = '#f6465d'
TEXT_COLOR = '#e6edf7'
MUTED_COLOR = '#9aa8bf'
GRID_COLOR = 'rgba(148,163,184,0.08)'
SANS = 'ui-sans-serif, system-ui, -apple-system, "Segoe UI", Inter, Roboto, sans-serif'
MONO = 'ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace'
GRAPH_CONFIG = {'scrollZoom': True, 'displaylogo': False,
                'modeBarButtonsToRemove': ['lasso2d', 'autoScale2d']}
# A small candle pair, the site's logo
LOGO_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 28 28'>"
    "<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>"
    "<stop offset='0' stop-color='%2322d3ee'/><stop offset='1' stop-color='%238b5cf6'/>"
    "</linearGradient></defs>"
    "<rect x='1' y='1' width='26' height='26' rx='8' fill='url(%23g)'/>"
    "<path d='M10 6v16M18 5v17' stroke='%23070b14' stroke-width='1.6' stroke-linecap='round'/>"
    "<rect x='7.5' y='10' width='5' height='8' rx='1.2' fill='%23070b14'/>"
    "<rect x='15.5' y='8' width='5' height='10' rx='1.2' fill='none' stroke='%23070b14' stroke-width='1.6'/>"
    "</svg>")


# Every page's <head>: sized for phones (including the notch, via
# viewport-fit=cover) and installable on an iPhone's Home Screen, where it opens
# full screen like an app. The icon and manifest paths are absolute because
# chart pages are served under their own prefix but /assets/ is always there.
PAGE_METAS = [
    {'name': 'viewport', 'content': 'width=device-width, initial-scale=1, viewport-fit=cover'},
    {'name': 'theme-color', 'content': '#070b14'},
    {'name': 'apple-mobile-web-app-capable', 'content': 'yes'},
    {'name': 'mobile-web-app-capable', 'content': 'yes'},
    {'name': 'apple-mobile-web-app-status-bar-style', 'content': 'black-translucent'},
    {'name': 'apple-mobile-web-app-title', 'content': 'Candles'},
    {'name': 'format-detection', 'content': 'telephone=no'},
]
INDEX_STRING = """<!DOCTYPE html>
<html lang="en">
<head>
{%metas%}
<title>{%title%}</title>
<link rel="icon" type="image/png" href="/assets/icon-192.png">
<link rel="apple-touch-icon" href="/assets/apple-touch-icon.png">
<link rel="manifest" href="/assets/manifest.json">
{%css%}
</head>
<body>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>"""
# Chart heights on a phone, where the desktop heights would fill several screens
PHONE_HEIGHT = 460
PHONE_MULTI_HEIGHT = 400
# A phone opens on a shorter window with fewer, wider candles: a week of
# 1-minute data (a quarter of daily data) at about 80 candles, against a month
# at about 400 on a computer
PHONE_TARGET_CANDLES = 80
PHONE_LOOKBACK = pd.DateOffset(days=7)
PHONE_DAILY_LOOKBACK = pd.DateOffset(months=3)
# On a phone Plotly's own gestures are off (assets/touchzoom.js does pinch and
# swipe), as are the double-tap jump to the whole history (too easy to trigger
# by accident) and the mode bar; buttons under the chart zoom and step too
PHONE_GRAPH_CONFIG = {'scrollZoom': False, 'doubleClick': False, 'displayModeBar': False,
                      'displaylogo': False}
# The touch buttons: id -> (label, what it does to the window)
TOUCH_BUTTONS = {
    'touch-left': ("‹  Earlier", 'left'),
    'touch-out': ("−", 'out'),
    'touch-reset': ("Reset", 'reset'),
    'touch-in': ("+", 'in'),
    'touch-right': ("Later  ›", 'right'),
}
# Narrowest window the + button zooms to
MIN_TOUCH_SPAN = pd.Timedelta(minutes=30)


def make_dash(name, title, **kwargs):
    """
    A Dash app with the site's page shell.
    """
    app = Dash(name, title=title, meta_tags=PAGE_METAS, **kwargs)
    app.index_string = INDEX_STRING
    return app


def is_phone():
    """
    Whether the request being answered comes from a phone, so a chart can be
    drawn compact: shorter, with tighter margins and a short title. iPads
    report themselves as Macs and get the full chart, which suits their size.
    """
    try:
        from flask import request
        agent = request.headers.get('User-Agent', '')
    except RuntimeError:
        # Outside a request (a script building a figure directly)
        return False
    return 'iPhone' in agent or 'iPod' in agent or ('Android' in agent and 'Mobile' in agent)


def candle_target():
    """
    About how many candles a chart should show for the device asking.
    """
    return PHONE_TARGET_CANDLES if is_phone() else TARGET_CANDLES


def default_start_for(source, interval, daily, phone):
    """
    First day of the window a page opens on.
    """
    first_day = source.start.date()
    if phone and interval not in DEFAULT_LOOKBACK:
        lookback = PHONE_DAILY_LOOKBACK if daily else PHONE_LOOKBACK
    elif interval in DEFAULT_LOOKBACK:
        lookback = DEFAULT_LOOKBACK[interval]
    else:
        lookback = pd.DateOffset(years=1) if daily else pd.DateOffset(months=1)
    return first_day if lookback is None else max(first_day, (source.end - lookback).date())


def touch_controls(phone):
    """
    The phone's zoom and step buttons. On a computer they are in the page but
    hidden, as the callbacks listen to them either way.
    """
    buttons = [html.Button(label, id=key, className=f'touch-btn touch-{action}')
               for key, (label, action) in TOUCH_BUTTONS.items()]
    return html.Div([
        html.Div(buttons, className='touch-buttons'),
        html.Div("Pinch to zoom · swipe sideways to move through time", className='touch-hint'),
    ], className='touch-controls', style=None if phone else {'display': 'none'})


def touch_window(trigger, view):
    """
    The window after a touch button press, worked out from the one on screen:
    + halves it around its middle, − doubles it, Earlier and Later step half a
    window. None for anything else (Reset goes back to the picked date range).
    """
    action = TOUCH_BUTTONS.get(trigger, (None, None))[1] if isinstance(trigger, str) else None
    if not view or action not in ('in', 'out', 'left', 'right'):
        return None
    start, end = pd.Timestamp(view['vis_start']), pd.Timestamp(view['vis_end'])
    span = end - start
    mid = start + span / 2
    if action == 'in':
        span = max(span / 2, MIN_TOUCH_SPAN)
        return mid - span / 2, mid + span / 2
    if action == 'out':
        return mid - span, mid + span
    step = span / 2 if action == 'right' else -span / 2
    return start + step, end + step


def style_figure(fig):
    """
    The dark theme for a chart: transparent so the page's card shows through,
    quiet grid lines, crosshair spikes and a dark hover box.
    """
    if is_phone():
        # On a phone the mode bar is always showing and sits over the title:
        # keep only pan, box select and reset
        fig.update_layout(modebar=dict(remove=[
            'toImage', 'zoom', 'zoomin', 'zoomout', 'autoscale', 'togglespikelines',
            'hoverclosest', 'hovercompare']))
        # Plotly has no pinch zoom and its own drags fight the page's scrolling,
        # so on a phone it keeps its hands off: assets/touchzoom.js does the
        # pinch and the sideways swipe, and refits the price scale as it goes
        fig.update_layout(dragmode=False)
        # A few level date labels, rather than many tilted ones, on a narrow screen
        fig.update_xaxes(fixedrange=True, nticks=4, tickangle=0)
        fig.update_yaxes(fixedrange=True)
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family=SANS, color=MUTED_COLOR, size=12),
        title=dict(x=0.012, xanchor='left', font=dict(size=15, color=TEXT_COLOR)),
        hoverlabel=dict(bgcolor='#111a2b', bordercolor='rgba(148,163,184,0.35)',
                        font=dict(family=MONO, color=TEXT_COLOR, size=12)),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color=TEXT_COLOR)),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zeroline=False, linecolor='rgba(148,163,184,0.18)',
                     showspikes=True, spikemode='across', spikesnap='cursor',
                     spikecolor='rgba(148,163,184,0.45)', spikethickness=1, spikedash='dot')
    fig.update_yaxes(gridcolor=GRID_COLOR, zeroline=False, tickfont=dict(family=MONO),
                     title_font=dict(color=MUTED_COLOR))
    return fig


def topbar(link=None):
    """
    The bar across the top of every page: the site's name and, if given, a
    (text, href) link on the right.
    """
    brand = html.A([html.Img(src=LOGO_SVG, width=28, height=28, alt=""),
                    html.Span(["Candle ", html.B("Charts")])],
                   href=link[1] if link else None, className='brand')
    right = html.A(link[0], href=link[1], className='topbar-link') if link else None
    return html.Header([brand, right], className='topbar')


def format_value(value, daily):
    """
    A price with as many decimals as it needs, or a rate as a percentage.
    """
    if value is None or pd.isna(value):
        return "—"
    if daily:
        return f"{value:.2f}%"
    return f"{value:,.4f}" if abs(value) < 1 else f"{value:,.2f}"


def format_change(change, pct, daily):
    """
    Text and direction class ('up', 'down' or 'flat') for a move.
    """
    if change is None or pd.isna(change):
        return "—", 'flat'
    direction = 'up' if change > 0 else 'down' if change < 0 else 'flat'
    arrow = {'up': '▲', 'down': '▼', 'flat': '■'}[direction]
    if daily:
        # Rates move in percentage points; basis points read better
        return f"{arrow} {change * 100:+.0f} bp", direction
    return f"{arrow} {change:+,.2f} ({pct:+.2f}%)", direction


def summarize(df):
    """
    Headline numbers for a ticker from its full history: the latest value, the
    move since the previous session, that session's range and volume, and the
    last year's range and move. Each lookup is a searchsorted, so this stays
    quick on a multi-million row frame.
    """
    index = df.index
    last_ts = index[-1]
    close = df['close']
    last = close.iloc[-1]

    session = index.searchsorted(last_ts.normalize())
    prev = close.iloc[session - 1] if session > 0 else None
    today = df.iloc[session:]

    year = index.searchsorted(last_ts - pd.DateOffset(years=1))
    past_year = df.iloc[year:]
    year_open = close.iloc[year - 1] if year > 0 else close.iloc[0]

    def move(base):
        if base is None or pd.isna(base) or not base:
            return None, None
        return last - base, (last - base) / base * 100

    change, pct = move(prev)
    year_change, year_pct = move(year_open)
    return {
        'last': last, 'asof': last_ts, 'change': change, 'pct': pct,
        'day_low': today['low'].min(), 'day_high': today['high'].max(),
        'day_volume': today['volume'].sum() if today['volume'].notna().any() else None,
        'year_low': past_year['low'].min(), 'year_high': past_year['high'].max(),
        'year_change': year_change, 'year_pct': year_pct, 'rows': len(df),
    }


def format_count(n):
    for size, suffix in ((1e9, 'B'), (1e6, 'M'), (1e3, 'K')):
        if n >= size:
            return f"{n / size:.1f}{suffix}"
    return f"{n:,.0f}"


def ticker_header(name, summary, daily, first_day, last_day, badge=None):
    """
    The top of a one-ticker page: the name, the latest value and its move, and
    a row of tiles with the session's and the year's numbers.
    """
    kind = badge or ("Rate" if daily else "Stock")
    pill_class = {'rate': 'kind-rate', 'etf': 'kind-etf'}.get(kind.split()[0].lower(), 'kind-stock')
    delta_text, direction = format_change(summary['change'], summary['pct'], daily)
    year_text, year_dir = format_change(summary['year_change'], summary['year_pct'], daily)
    asof_fmt = '%b %d, %Y' if daily else '%b %d, %Y %H:%M'

    def tile(label, value, note=None, cls=''):
        return html.Div([html.Div(label, className='tile-label'),
                         html.Div(value, className=f'tile-value {cls}'),
                         html.Div(note, className='tile-note') if note else None],
                        className='tile')

    v = lambda x: format_value(x, daily)
    tiles = [
        tile("Last session range", f"{v(summary['day_low'])} – {v(summary['day_high'])}"),
        tile("52-week range", f"{v(summary['year_low'])} – {v(summary['year_high'])}"),
        tile("1-year change", year_text, cls=year_dir),
    ]
    if summary['day_volume'] is not None:
        tiles.append(tile("Last session volume", format_count(summary['day_volume'])))
    tiles.append(tile("History", f"{format_count(summary['rows'])} "
                                 f"{'days' if daily else 'bars'}",
                      f"{first_day:%b %Y} → {last_day:%b %Y}"))

    return html.Div([
        html.Div([
            html.Div([
                html.Div([html.H1(name), html.Span(kind, className=f'pill {pill_class}')],
                         className='ticker-title'),
                html.Div(f"{'Daily' if daily else '1-minute'} data · "
                         f"{first_day:%b %d, %Y} to {last_day:%b %d, %Y}",
                         className='ticker-sub'),
            ], className='rise d1'),
            html.Div([
                html.Span(v(summary['last']), className='price'),
                html.Span(delta_text, className=f'delta {direction}'),
                html.Div(f"Last at {summary['asof'].strftime(asof_fmt)} · change vs previous session",
                         className='price-asof'),
            ], className='price-block rise d2'),
        ], className='ticker-hero'),
        html.Div(tiles, className='tiles rise d3'),
    ])


def series_card(name, summary, daily, color, badge=None, role=None):
    """
    One ticker's card on a multi-ticker page, edged in its overlay colour.
    """
    delta_text, direction = format_change(summary['change'], summary['pct'], daily)
    kind = badge or ("Rate" if daily else "Stock")
    pill_class = {'rate': 'kind-rate', 'etf': 'kind-etf'}.get(kind.split()[0].lower(), 'kind-stock')
    return html.Div([
        html.Div([html.Span(name), html.Span(kind, className=f'pill {pill_class}')], className='name'),
        html.Div([html.Span(format_value(summary['last'], daily), className='price'),
                  html.Span(delta_text, className=f'delta {direction}')],
                 className='price-block'),
        html.Div(role, className='meta') if role else None,
    ], className='series-card', style={'--swatch': color})


def toolbar(first_day, last_day, default_start, sizes, interval, daily, phone=False):
    """
    The date range, candle size, session and zoom controls over the charts.
    """
    return html.Div([
        html.Div([
            html.Span("Range", className='control-label'),
            dcc.DatePickerRange(
                id='date-range',
                min_date_allowed=first_day,
                max_date_allowed=last_day,
                start_date=default_start,
                end_date=last_day,
                display_format='YYYY-MM-DD',
            ),
        ], className='control'),
        html.Div([
            html.Span("Candles", className='control-label'),
            dcc.Dropdown(
                id='interval',
                options=[{'label': k, 'value': k} for k in sizes],
                value=interval if interval in sizes else AUTO,
                clearable=False,
                searchable=False,
                style={'width': '150px'},
            ),
        ], className='control'),
        dcc.Checklist(
            id='session',
            options=[{'label': ' Regular hours only (9:30–16:00)', 'value': 'regular'}],
            value=[] if daily else ['regular'],
            # A daily series has no session hours to filter
            style={'display': 'none'} if daily else None,
            className='control',
        ),
        html.Div(className='toolbar-spacer'),
        html.Button('Zoom to selection', id='zoom-selection', disabled=True,
                    title='Draw a box with the Box Select tool in the chart first',
                    className='btn-ghost', style={'display': 'none'} if phone else None),
    ], className='toolbar rise d4')


def chart_card(graph, phone=False):
    # delay_show keeps the spinner from flashing on the quick renders; the
    # overlay keeps the old chart visible while the new one is built. On a
    # phone the chart is not dimmed at all: after a pinch the finer candles
    # just swap in. phone-chart marks the chart for assets/touchzoom.js
    if phone:
        return html.Div(dcc.Loading(graph, delay_show=1500, type='dot', color='#22d3ee',
                                    overlay_style={'visibility': 'visible', 'opacity': 1}),
                        className='chart-card phone-chart rise d5')
    return html.Div(dcc.Loading(graph, delay_show=400, type='dot', color='#22d3ee',
                                overlay_style={'visibility': 'visible', 'opacity': 0.45}),
                    className='chart-card rise d5')


def build_figure(bars, ticker, rule, regular_hours, vis_start, vis_end, label, note,
                 price_range=None, value_label="Price", height=800):
    # A series with no volume (rates) gets the whole height for its candles
    show_volume = bars['volume'].notna().any()
    if show_volume:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            vertical_spacing=0.03, row_heights=[0.78, 0.22])
    else:
        fig = make_subplots(rows=1, cols=1)

    fig.add_trace(go.Candlestick(
        x=bars.index, open=bars['open'], high=bars['high'],
        low=bars['low'], close=bars['close'], name=ticker,
        increasing=dict(line=dict(color=UP_COLOR, width=1), fillcolor=UP_COLOR),
        decreasing=dict(line=dict(color=DOWN_COLOR, width=1), fillcolor=DOWN_COLOR),
    ), row=1, col=1)

    if show_volume:
        colors = [faded(UP_COLOR, 0.45) if c >= o else faded(DOWN_COLOR, 0.45)
                  for o, c in zip(bars['open'], bars['close'])]
        fig.add_trace(go.Bar(x=bars.index, y=bars['volume'], marker_color=colors,
                             name='Volume', showlegend=False), row=2, col=1)

    size = RULE_LABELS.get(rule, rule)
    if label == AUTO:
        size += " (auto)"
    compact = is_phone()
    if compact:
        # A phone is too narrow for the full title: name and size on one line,
        # the window under it, the how-to left to the page
        title = f"{ticker} &nbsp;·&nbsp; {size}"
        subtitle = note or format_window(vis_start, vis_end, rule)
    else:
        title = f"{ticker} &nbsp;·&nbsp; {size} &nbsp;·&nbsp; {format_window(vis_start, vis_end, rule)}"
        subtitle = note or ("Drag to pan · scroll to zoom · double-click to fit all · "
                            "Box Select then 'Zoom to selection' to zoom into a box")
    title += f"<br><span style='font-size:12px;color:{MUTED_COLOR}'>{subtitle}</span>"

    fig.update_layout(
        title=title,
        height=PHONE_HEIGHT if compact else height,
        showlegend=False,
        xaxis_rangeslider_visible=False,
        margin=dict(l=44, r=8, t=64, b=28) if compact else dict(l=64, r=24, t=78, b=36),
        hovermode='x unified',
        # Plotly drags a zoom box by default; panning is what this chart is for
        dragmode='pan',
        # Keep the browser's own pan/zoom state out of the way of the range we set
        uirevision=f"{vis_start.isoformat()}|{vis_end.isoformat()}|{rule}|{regular_hours}",
    )
    fig.update_xaxes(rangebreaks=rangebreaks_for(bars, rule, regular_hours),
                     range=[vis_start, vis_end])

    fitted_price, volume_range = axis_ranges(bars, vis_start, vis_end)
    price_range = price_range or fitted_price
    fig.update_yaxes(title_text=value_label, range=price_range, row=1, col=1)
    if show_volume:
        fig.update_yaxes(title_text="Volume", range=volume_range, row=2, col=1)
    return style_figure(fig)


def create_app(ticker, df, daily=False, interval=AUTO, nav=None, badge=None, **dash_kwargs):
    """
    One ticker's chart page. nav, if given, replaces the plain top bar (the
    website uses it for a link back to the ticker picker); badge labels the
    kind of ticker ("ETF"); dash_kwargs go to Dash(), e.g. the URL prefix the
    page is served under.
    """
    source = BarSource(df, daily=daily)
    first_day = source.start.date()
    last_day = source.end.date()
    sizes = [AUTO] + [k for k, rule in INTERVAL_RULES.items() if rule in source.ladder]
    value_label = "Rate (%)" if daily else "Price"
    header = ticker_header(ticker, summarize(df), daily, first_day, last_day, badge)

    def layout():
        # Built per visit, so a phone gets its shorter window and touch controls
        phone = is_phone()
        return html.Div([
            nav if nav is not None else topbar(),
            html.Main([
                header,
                toolbar(first_day, last_day, default_start_for(source, interval, daily, phone),
                        sizes, interval, daily, phone),
                chart_card(dcc.Graph(id='chart',
                                     config=PHONE_GRAPH_CONFIG if phone else GRAPH_CONFIG), phone),
                touch_controls(phone),
                dcc.Store(id='view'),
            ], className='chart-page'),
        ])

    app = make_dash(__name__, f"{ticker} · Candle Charts", **dash_kwargs)
    app.layout = layout

    @app.callback(
        Output('zoom-selection', 'disabled'),
        Input('chart', 'selectedData'),
    )
    def toggle_zoom_button(selected):
        return selection_range(selected) is None

    @app.callback(
        Output('chart', 'figure'),
        Output('view', 'data'),
        Output('chart', 'selectedData'),
        Input('date-range', 'start_date'),
        Input('date-range', 'end_date'),
        Input('interval', 'value'),
        Input('session', 'value'),
        Input('chart', 'relayoutData'),
        Input('zoom-selection', 'n_clicks'),
        *[Input(key, 'n_clicks') for key in TOUCH_BUTTONS],
        State('chart', 'selectedData'),
        State('view', 'data'),
    )
    def update_chart(start_date, end_date, label, session, relayout, _clicks, *rest):
        selected, view = rest[-2:]
        regular_hours = 'regular' in (session or []) and not daily
        price_range = None
        # The drawn box disappears with the redraw, so drop its stale selection too
        clear_selection = no_update

        if ctx.triggered_id == 'chart':
            wanted = visible_range(relayout)
            if wanted is None:
                # A y-axis drag, a hover change, the initial autosize: nothing to redraw
                return no_update, no_update, no_update
            vis_start, vis_end = ((source.start, source.end) if wanted == 'all' else wanted)
        elif ctx.triggered_id == 'zoom-selection':
            box = selection_range(selected)
            if box is None:
                return no_update, no_update, no_update
            vis_start, vis_end, price_range = box
            clear_selection = None
        elif touch_window(ctx.triggered_id, view):
            vis_start, vis_end = touch_window(ctx.triggered_id, view)
        elif ctx.triggered_id in ('interval', 'session') and view:
            # Changing candle size or session should stay where the user is looking
            vis_start = pd.Timestamp(view['vis_start'])
            vis_end = pd.Timestamp(view['vis_end'])
        else:
            vis_start = pd.Timestamp(start_date or first_day)
            vis_end = pd.Timestamp(end_date or last_day) + pd.Timedelta(days=1)

        vis_start, vis_end = clamp_window(source, vis_start, vis_end)

        note = ""
        minutes = source.minute_count(vis_start, vis_end, regular_hours)
        if label == AUTO:
            rule = source.rule_for(vis_start, vis_end, regular_hours, candle_target())
        else:
            rule = INTERVAL_RULES[label]
            # A fine candle over a wide window would hand the browser millions of
            # candles, so fall back to the auto size rather than wedge the page
            if minutes / RULE_MINUTES[rule] > MAX_CANDLES:
                rule = source.rule_for(vis_start, vis_end, regular_hours, candle_target())
                note = (f"{label} candles would be too many to draw over this range; "
                        f"showing {RULE_LABELS[rule]} instead.")

        # The end of a phone gesture (assets/touchzoom.js) always gets a figure
        # back, as the browser cannot keep the range it drew on its own
        touched = isinstance(relayout, dict) and 'meta' in relayout
        if ctx.triggered_id == 'chart' and not touched and served_by_browser(
                source, view, vis_start, vis_end, label, rule, regular_hours):
            return no_update, no_update, no_update

        def around(start, end):
            # A view already dense enough to be slow to draw is not worth a margin
            if source.minute_count(start, end, regular_hours) / RULE_MINUTES[rule] > 2 * TARGET_CANDLES:
                return start, end
            return load_window(source, start, end)

        load_start, load_end = around(vis_start, vis_end)
        bars = source.bars(load_start, load_end, rule, regular_hours)

        if bars.empty:
            # The whole window sits in a gap; cast wider to find the nearest bars
            load_start = max(vis_start - pd.Timedelta(days=10), source.start)
            load_end = min(vis_end + pd.Timedelta(days=10), source.end)
            bars = source.bars(load_start, load_end, rule, regular_hours)

        snapped = snap_to_bars(bars, vis_start, vis_end)
        if snapped != (vis_start, vis_end):
            vis_start, vis_end = snapped
            load_start, load_end = around(vis_start, vis_end)
            bars = source.bars(load_start, load_end, rule, regular_hours)

        if bars.empty and not note:
            note = "No data in this range."

        fig = build_figure(bars, ticker, rule, regular_hours,
                           vis_start, vis_end, label, note, price_range, value_label)
        new_view = {
            'vis_start': vis_start.isoformat(), 'vis_end': vis_end.isoformat(),
            'load_start': load_start.isoformat(), 'load_end': load_end.isoformat(),
            'rule': rule, 'label': label, 'regular': regular_hours,
        }
        return fig, new_view, clear_selection

    return app

# Candle colours for the secondaries on the overlay, clear of the primary's green/red
OVERLAY_COLORS = ['#60a5fa', '#fbbf24', '#c084fc', '#f472b6', '#22d3ee', '#a3e635', '#fb923c']
# Height of each chart when several tickers are on the page
MULTI_HEIGHT = 650


class Series:
    """
    One ticker on a multi-ticker page: its name, its bars and how to label it.
    """

    def __init__(self, name, df, daily, badge=None):
        self.name = name
        # What kind of ticker it is ("ETF", "Stock", ...) for its card
        self.badge = badge
        self.source = BarSource(df, daily=daily)
        self.daily = daily
        self.value_label = f"{name} rate (%)" if daily else f"{name} price"

    def rule(self, rule):
        """
        The candle size this series can offer for the page's candle size; a daily
        series has nothing finer than a day.
        """
        return rule if rule in self.source.ladder else self.source.ladder[0]


def faded(hex_color, alpha=0.2):
    """
    rgba() form of a #rrggbb colour at the given opacity.
    """
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def session_candles(series, bars, color, axis, regular_hours):
    """
    Daily candles drawn across their whole session on an intraday axis.

    A daily series (rates) on the overlay of an intraday view would otherwise
    be one thin candle per day lost among the intraday ones, so each day's
    candle is drawn as a bar body spanning the day's session, with a thin bar
    for the wick, matching the daily candles in the series' own chart.
    """
    open_hour, close_hour = (9.5, 16) if regular_hours else (4, 20)
    session_ms = (close_hour - open_hour) * 3600 * 1000
    mid = bars.index + pd.Timedelta(hours=(open_hour + close_hour) / 2)

    rising = bars['close'] >= bars['open']
    body_low = bars[['open', 'close']].min(axis=1)
    body = (bars['close'] - bars['open']).abs()
    # An unchanged day would have no body at all; give it a sliver to see
    sliver = (bars['high'].max() - bars['low'].min()) * 0.004 or 0.001
    body = body.clip(lower=sliver)

    hover = (f"{series.name} O %{{customdata[0]:.2f}} H %{{customdata[1]:.2f}} "
             f"L %{{customdata[2]:.2f}} C %{{customdata[3]:.2f}}<extra></extra>")
    # The wick is drawn above and below the body only, so it does not show
    # through a hollow body
    body_high = bars[['open', 'close']].max(axis=1)
    wicks = [go.Bar(x=mid, y=top - bottom, base=bottom, width=session_ms * 0.03,
                    marker=dict(color=color, line=dict(width=0)), yaxis=axis,
                    legendgroup=series.name, showlegend=False, hoverinfo='skip')
             for bottom, top in ((body_high, bars['high']), (bars['low'], body_low))]
    candle = go.Bar(x=mid, y=body, base=body_low, width=session_ms * 0.8,
                    marker=dict(color=[faded(color, 0.12) if r else faded(color, 0.55)
                                       for r in rising],
                                line=dict(color=color, width=1)),
                    yaxis=axis, name=series.name, legendgroup=series.name,
                    customdata=bars[['open', 'high', 'low', 'close']].values,
                    hovertemplate=hover)
    return [*wicks, candle], bars.set_index(mid)


def build_overlay_figure(primary, primary_bars, secondaries, rule, regular_hours,
                         vis_start, vis_end, label, note, price_range=None):
    """
    Every ticker's candles on one chart: the primary in green/red on the left
    price scale, each secondary in its own colour on its own scale. The
    secondaries' scales are hidden to keep the full width for the candles;
    hovering shows each ticker's prices.

    secondaries is a list of (Series, bars) pairs.
    """
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=primary_bars.index, open=primary_bars['open'], high=primary_bars['high'],
        low=primary_bars['low'], close=primary_bars['close'], name=primary.name,
        increasing=dict(line=dict(color=UP_COLOR, width=1), fillcolor=UP_COLOR),
        decreasing=dict(line=dict(color=DOWN_COLOR, width=1), fillcolor=DOWN_COLOR),
    ))

    axes = {}
    for k, (series, bars) in enumerate(secondaries):
        color = OVERLAY_COLORS[k % len(OVERLAY_COLORS)]
        axis = f"y{k + 2}"
        if series.daily and rule not in DAY_OR_LONGER and not bars.empty:
            traces, bars = session_candles(series, bars, color, axis, regular_hours)
            fig.add_traces(traces)
        else:
            # Up candles hollow and down candles solid, so direction reads
            # without the green/red that belongs to the primary
            fig.add_trace(go.Candlestick(
                x=bars.index, open=bars['open'], high=bars['high'],
                low=bars['low'], close=bars['close'], name=series.name, yaxis=axis,
                increasing=dict(line=dict(color=color), fillcolor=faded(color, 0.12)),
                decreasing=dict(line=dict(color=color), fillcolor=faded(color, 0.55)),
            ))
        fitted, _ = axis_ranges(bars, vis_start, vis_end)
        axes[f"yaxis{k + 2}"] = dict(overlaying='y', range=fitted, visible=False)

    size = RULE_LABELS.get(rule, rule)
    if label == AUTO:
        size += " (auto)"
    names = ", ".join(series.name for series, _ in secondaries)
    compact = is_phone()
    title = (f"{primary.name} with {names} &nbsp;·&nbsp; {size} &nbsp;·&nbsp; "
             f"{format_window(vis_start, vis_end, rule)}")
    subtitle = note or (f"Price scale is {primary.name}'s; each other ticker is scaled to fill "
                        f"the chart (up hollow, down solid) · hover for prices · "
                        f"drag to pan · scroll to zoom")
    if compact:
        # No room for the legend over the subtitle; the ticker cards above the
        # chart show each ticker's colour
        fig.update_layout(showlegend=False)
        title = f"{primary.name} + {names} &nbsp;·&nbsp; {size}"
        subtitle = note or format_window(vis_start, vis_end, rule)
    title += f"<br><span style='font-size:12px;color:{MUTED_COLOR}'>{subtitle}</span>"

    fitted_price, _ = axis_ranges(primary_bars, vis_start, vis_end)
    fig.update_layout(
        title=title,
        height=PHONE_MULTI_HEIGHT if compact else MULTI_HEIGHT,
        legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='right', x=1),
        xaxis=dict(rangeslider_visible=False,
                   rangebreaks=rangebreaks_for(primary_bars, rule, regular_hours),
                   range=[vis_start, vis_end]),
        yaxis=dict(title=dict(text=primary.value_label), range=price_range or fitted_price),
        margin=dict(l=44, r=8, t=80, b=28) if compact else dict(l=64, r=24, t=88, b=36),
        hovermode='x unified',
        # Session-wide daily candles are bars; keep them on top of one another
        barmode='overlay',
        dragmode='pan',
        uirevision=f"{vis_start.isoformat()}|{vis_end.isoformat()}|{rule}|{regular_hours}",
        **axes,
    )
    return style_figure(fig)


def create_multi_app(series_list, interval=AUTO, nav=None, **dash_kwargs):
    """
    One page for several tickers: an overlay of them all on top, then each
    ticker's own candle chart, all sharing one time window.

    The first series is the primary; it sets the window bounds, the candle
    size and the gaps hidden on the overlay's time axis.
    """
    primary = series_list[0]
    secondaries = series_list[1:]
    source = primary.source
    first_day = source.start.date()
    last_day = source.end.date()
    sizes = [AUTO] + [k for k, rule in INTERVAL_RULES.items() if rule in source.ladder]
    names = [series.name for series in series_list]
    kind = "daily" if primary.daily else "1-minute"

    # Chart 0 is the overlay; chart i + 1 is series i on its own
    def chart(index, phone):
        return chart_card(dcc.Graph(id={'type': 'chart', 'index': index},
                                    config=PHONE_GRAPH_CONFIG if phone else GRAPH_CONFIG), phone)

    app = make_dash(__name__, f"{' · '.join(names)} · Candle Charts", **dash_kwargs)
    cards = [series_card(primary.name, summarize(primary.source.df), primary.daily, TEXT_COLOR,
                         primary.badge, "Primary · green/red candles · price scale")]
    cards += [series_card(series.name, summarize(series.source.df), series.daily,
                          OVERLAY_COLORS[k % len(OVERLAY_COLORS)], series.badge,
                          "Overlay · scaled to fill the chart")
              for k, series in enumerate(secondaries)]
    def layout():
        # Built per visit, so a phone gets its shorter window and touch controls
        phone = is_phone()
        return html.Div([
        nav if nav is not None else topbar(),
        html.Main([
            html.Div([
                html.Div([
                    html.Div([html.H1(primary.name),
                              html.Span(f"vs {', '.join(names[1:])}", className='ticker-sub',
                                        style={'fontSize': '20px', 'marginTop': 0})],
                             className='ticker-title'),
                    html.Div(f"{kind.capitalize()} data · {first_day:%b %d, %Y} to "
                             f"{last_day:%b %d, %Y} · {len(names)} tickers on one time axis",
                             className='ticker-sub'),
                ], className='rise d1'),
            ], className='ticker-hero'),
            html.Div(cards, className='series-cards rise d2'),
            toolbar(first_day, last_day,
                    default_start_for(source, interval, primary.daily, phone),
                    sizes, interval, primary.daily, phone),
            chart(0, phone),
            touch_controls(phone),
            html.Div("Individual charts", className='subhead'),
            *[chart(i + 1, phone) for i in range(len(series_list))],
            dcc.Store(id='view'),
            dcc.Store(id='selection'),
        ], className='chart-page'),
        ])

    app.layout = layout

    n_charts = len(series_list) + 1

    @app.callback(
        Output('selection', 'data'),
        Input({'type': 'chart', 'index': ALL}, 'selectedData'),
    )
    def remember_selection(_selected):
        # Whichever chart a box was last drawn on is the one to zoom into
        if not isinstance(ctx.triggered_id, dict):
            return no_update
        selected = ctx.triggered[0]['value']
        if selection_range(selected) is None:
            return None
        return {'index': ctx.triggered_id['index'], 'selected': selected}

    @app.callback(
        Output('zoom-selection', 'disabled'),
        Input('selection', 'data'),
    )
    def toggle_zoom_button(selection):
        return not selection

    @app.callback(
        Output({'type': 'chart', 'index': ALL}, 'figure'),
        Output('view', 'data'),
        Output({'type': 'chart', 'index': ALL}, 'selectedData'),
        Input('date-range', 'start_date'),
        Input('date-range', 'end_date'),
        Input('interval', 'value'),
        Input('session', 'value'),
        Input({'type': 'chart', 'index': ALL}, 'relayoutData'),
        Input('zoom-selection', 'n_clicks'),
        *[Input(key, 'n_clicks') for key in TOUCH_BUTTONS],
        State('selection', 'data'),
        State('view', 'data'),
    )
    def update_charts(start_date, end_date, label, session, _relayouts, _clicks, *rest):
        selection, view = rest[-2:]
        unchanged = [no_update] * n_charts, no_update, [no_update] * n_charts
        regular_hours = 'regular' in (session or []) and not primary.daily
        price_range, box_chart = None, None
        clear_selection = [no_update] * n_charts
        trigger = ctx.triggered_id

        if isinstance(trigger, dict):
            wanted = visible_range(ctx.triggered[0]['value'])
            if wanted is None:
                return unchanged
            vis_start, vis_end = (source.start, source.end) if wanted == 'all' else wanted
            touched = 'meta' in (ctx.triggered[0]['value'] or {})
            if view and wanted != 'all' and not touched:
                # Redrawn charts echo back the range they were given; that is
                # not a move, and redrawing again would loop
                prev_start, prev_end = pd.Timestamp(view['vis_start']), pd.Timestamp(view['vis_end'])
                tol = (prev_end - prev_start) * 0.01
                if abs(vis_start - prev_start) <= tol and abs(vis_end - prev_end) <= tol:
                    return unchanged
        elif trigger == 'zoom-selection':
            box = selection_range((selection or {}).get('selected'))
            if box is None:
                return unchanged
            vis_start, vis_end, price_range = box
            box_chart = selection['index']
            clear_selection = [None] * n_charts
        elif touch_window(trigger, view):
            vis_start, vis_end = touch_window(trigger, view)
        elif trigger in ('interval', 'session') and view:
            vis_start = pd.Timestamp(view['vis_start'])
            vis_end = pd.Timestamp(view['vis_end'])
        else:
            vis_start = pd.Timestamp(start_date or first_day)
            vis_end = pd.Timestamp(end_date or last_day) + pd.Timedelta(days=1)

        vis_start, vis_end = clamp_window(source, vis_start, vis_end)

        note = ""
        minutes = source.minute_count(vis_start, vis_end, regular_hours)
        if label == AUTO:
            rule = source.rule_for(vis_start, vis_end, regular_hours, candle_target())
        else:
            rule = INTERVAL_RULES[label]
            if minutes / RULE_MINUTES[rule] > MAX_CANDLES:
                rule = source.rule_for(vis_start, vis_end, regular_hours, candle_target())
                note = (f"{label} candles would be too many to draw over this range; "
                        f"showing {RULE_LABELS[rule]} instead.")

        def around(start, end):
            if source.minute_count(start, end, regular_hours) / RULE_MINUTES[rule] > 2 * TARGET_CANDLES:
                return start, end
            return load_window(source, start, end)

        load_start, load_end = around(vis_start, vis_end)
        primary_bars = source.bars(load_start, load_end, rule, regular_hours)
        if primary_bars.empty:
            load_start = max(vis_start - pd.Timedelta(days=10), source.start)
            load_end = min(vis_end + pd.Timedelta(days=10), source.end)
            primary_bars = source.bars(load_start, load_end, rule, regular_hours)

        snapped = snap_to_bars(primary_bars, vis_start, vis_end)
        if snapped != (vis_start, vis_end):
            vis_start, vis_end = snapped
            load_start, load_end = around(vis_start, vis_end)
            primary_bars = source.bars(load_start, load_end, rule, regular_hours)

        def series_bars(series):
            if series is primary:
                return primary_bars
            own_rule = series.rule(rule)
            start = load_start
            if own_rule != rule:
                # A daily series in an intraday view: reach back far enough to
                # have the close that holds at the start of the window
                start = load_start - pd.Timedelta(days=7)
            return series.source.bars(start, load_end, own_rule,
                                      regular_hours and not series.daily)

        all_bars = [series_bars(series) for series in series_list]

        figures = [build_overlay_figure(
            primary, primary_bars, list(zip(secondaries, all_bars[1:])), rule, regular_hours,
            vis_start, vis_end, label, note, price_range if box_chart == 0 else None)]
        for i, (series, bars) in enumerate(zip(series_list, all_bars)):
            own_rule = series.rule(rule)
            own_note = note
            if bars.empty:
                own_note = f"No {series.name} data in this range."
            elif own_rule != rule:
                own_note = f"{series.name} has one value per day, so it is shown as daily candles."
            figures.append(build_figure(
                bars, series.name, own_rule, regular_hours and not series.daily,
                vis_start, vis_end, label if own_rule == rule else "", own_note,
                price_range if box_chart == i + 1 else None,
                series.value_label, height=MULTI_HEIGHT))
        if is_phone():
            for fig in figures[1:]:
                fig.update_layout(height=PHONE_MULTI_HEIGHT)

        new_view = {'vis_start': vis_start.isoformat(), 'vis_end': vis_end.isoformat(),
                    'rule': rule, 'label': label, 'regular': regular_hours}
        return figures, new_view, clear_selection

    return app


def load_series(ticker, args):
    """
    Find, fetch if needed, and read one ticker's data. Returns (df, is_rate_series).
    """
    rates = args.rates or is_rate_series(
        ticker, os.path.expanduser(args.data_dir or DEFAULT_RATES_DIR))
    if rates:
        data_dir = os.path.expanduser(args.data_dir or DEFAULT_RATES_DIR)
        local_path, remote_path = rates_paths(ticker, data_dir, args.remote or DEFAULT_RATES_REMOTE)
    elif args.data_dir or args.remote:
        # An explicit location means just that location, stock or ETF
        data_dir = os.path.expanduser(args.data_dir or DEFAULT_DATA_DIR)
        local_path, remote_path = stock_paths(ticker, data_dir, args.remote or DEFAULT_REMOTE)
    else:
        local_path, remote_path = find_ticker_paths(ticker, fetch=not args.no_fetch)
    file_path = ensure_local_file(local_path, remote_path, fetch=not args.no_fetch)

    print(f"Loading {file_path}")
    df = read_rates_file(file_path) if rates else read_stock_file(file_path)
    if df.empty:
        raise SystemExit(f"{file_path} has no rows")
    kind = "daily" if rates else "1-minute"
    print(f"Loaded {len(df):,} {kind} bars from {df.index.min()} to {df.index.max()}")
    return df, rates


def main():
    parser = argparse.ArgumentParser(description='Interactive candlestick chart from 1-minute OHLCV data.')
    parser.add_argument('tickers', nargs='+', metavar='ticker',
                        help='Ticker symbol, e.g. AA, or a rate series, e.g. DGS10. Give several '
                             'to overlay them: the first is the primary, the rest are secondaries')
    parser.add_argument('--rates', action='store_true',
                        help=f'Chart every ticker as a daily rate series <ticker>{RATES_SUFFIX} even if the '
                             f'name is not recognised as one (DGS10 etc. are detected automatically)')
    parser.add_argument('--data-dir',
                        help=f'Local data directory (default {DEFAULT_DATA_DIR}, then {DEFAULT_ETF_DIR}, '
                             f'or {DEFAULT_RATES_DIR} for a rate series)')
    parser.add_argument('--remote',
                        help=f'scp source for missing or stale files (default {DEFAULT_REMOTE}, '
                             f'then {DEFAULT_ETF_REMOTE}, '
                             f'or {DEFAULT_RATES_REMOTE} for a rate series)')
    parser.add_argument('--interval', default=AUTO, choices=[AUTO, *INTERVAL_RULES],
                        help='Candle size to open with (default Auto)')
    parser.add_argument('--no-fetch', action='store_true',
                        help='Never contact the trader box: use the local file as is, '
                             'and fail if the ticker is not already local')
    parser.add_argument('--port', type=int, default=8050, help='Port for the web UI (default 8050)')
    parser.add_argument('--no-browser', action='store_true',
                        help='Do not open a browser; just print the URL')
    parser.add_argument('--host', default='127.0.0.1',
                        help='Address to listen on (default 127.0.0.1, reachable only from this '
                             'machine or through a reverse proxy such as Caddy)')
    parser.add_argument('--production', action='store_true',
                        help='Serve with waitress (pip install waitress) instead of the Flask '
                             'development server, for running as a website behind Caddy')
    args = parser.parse_args()

    # dict.fromkeys drops repeats while keeping the order, so the primary stays first
    tickers = list(dict.fromkeys(t.upper() for t in args.tickers))
    if len(tickers) == 1:
        df, rates = load_series(tickers[0], args)
        app = create_app(tickers[0], df, daily=rates, interval=args.interval)
    else:
        series_list = []
        for ticker in tickers:
            df, rates = load_series(ticker, args)
            series_list.append(Series(ticker, df, rates))
        app = create_multi_app(series_list, interval=args.interval)

    url = f"http://{args.host}:{args.port}"
    print(f"Serving {', '.join(tickers)} at {url}  (ctrl-c to stop)")
    if not args.no_browser and not args.production:
        # The server blocks below, so hand the browser off to a timer
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    try:
        if args.production:
            from waitress import serve
            serve(app.server, host=args.host, port=args.port, threads=8)
        else:
            app.run(debug=False, host=args.host, port=args.port)
    except OSError as exc:
        raise SystemExit(f"Could not serve on port {args.port}: {exc}\n"
                         f"Another chart may already be running; try --port {args.port + 1}")


if __name__ == "__main__":
    main()
