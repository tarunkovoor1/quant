#!/usr/bin/env python3
"""
The candle charts as a website: visitors start on a page with no data, pick the
tickers they want, and get the same interactive chart candlechart.py draws.

  /                    the ticker picker
  /chart/AA/           AA's chart
  /chart/AA,SPY,DGS10/ AA overlaid with SPY and the 10-year rate

A chart page is built the first time someone asks for it, from the files
already on this server (nothing is ever fetched from another box on a visitor's
behalf), and kept in memory so the next visitor gets it straight away. Only the
most recently used pages are kept, and a page is rebuilt when its data file
changes on disk.

Usage:
    ./chartsite.py                       # http://127.0.0.1:8050, behind Caddy
    ./chartsite.py --port 8051 --dev     # Flask development server, for testing

Requires: pip install dash plotly pandas waitress
"""

import os
import re
import html as htmltext
import time
import random
import argparse
import threading
from collections import OrderedDict
from urllib.parse import quote

from dash import dcc, html, Input, Output, State, ALL, ctx, no_update

from candlechart import (
    AUTO, DEFAULT_DATA_DIR, DEFAULT_ETF_DIR, DEFAULT_RATES_DIR, FILE_SUFFIX, RATES_SUFFIX,
    DOWN_COLOR, OVERLAY_COLORS, UP_COLOR, Series, create_app, create_multi_app, faded,
    make_dash, read_rates_file, read_stock_file, topbar,
)

# Most tickers on one page: the overlay gets hard to read past this, and each
# one is a full history held in memory
MAX_TICKERS = 4
# Chart pages kept in memory; the least recently used is dropped past this
MAX_CACHED_PAGES = 8
# How often the picker's list of tickers is rebuilt from the data directories
CATALOG_TTL = 600

TICKER_PATTERN = re.compile(r"^[A-Z0-9.\-]{1,12}$")
KIND_LABELS = {'stock': 'Stock', 'etf': 'ETF', 'rate': 'Treasury rate'}
KIND_BADGES = {'stock': 'Stock', 'etf': 'ETF', 'rate': 'Rate'}

# One-click tickers on the landing page; any not on this server are left out
QUICK_PICKS = ['SPY', 'QQQ', 'AAPL', 'NVDA', 'MSFT', 'TSLA', 'AMZN', 'META', 'GLD', 'TLT', 'DGS10']
# Ready-made overlays on the landing page: tickers, heading, one line about it
COMBOS = [
    (['NVDA', 'QQQ'], "A leader vs its index",
     "NVDA against the Nasdaq-100: see where it ran ahead and where it lagged."),
    (['SPY', 'DGS10'], "Stocks vs the 10-year yield",
     "The S&P 500 on the same time axis as the 10-year Treasury rate."),
    (['GLD', 'TLT'], "Gold vs long bonds",
     "Two places money hides, overlaid minute by minute."),
    (['AAPL', 'MSFT', 'GOOGL'], "Big tech, side by side",
     "Three megacaps on one chart, each scaled to fill it."),
]


# --- What can be charted -------------------------------------------------------

_catalog = {'at': 0.0, 'files': {}}
_catalog_lock = threading.Lock()


def scan_catalog():
    """
    {ticker: (kind, path)} for every data file on this server. Stocks win over
    ETFs of the same name, matching candlechart.py's search order.
    """
    files = {}
    for kind, root in (('rate', DEFAULT_RATES_DIR), ('etf', DEFAULT_ETF_DIR),
                       ('stock', DEFAULT_DATA_DIR)):
        suffix = RATES_SUFFIX if kind == 'rate' else FILE_SUFFIX
        dirs = [root] if kind == 'rate' else \
            [e.path for e in os.scandir(root) if e.is_dir()] if os.path.isdir(root) else []
        for d in dirs:
            for entry in os.scandir(d):
                if entry.name.endswith(suffix):
                    ticker = entry.name[:-len(suffix)].upper()
                    if TICKER_PATTERN.match(ticker):
                        files[ticker] = (kind, entry.path)
    return files


def catalog():
    with _catalog_lock:
        if time.time() - _catalog['at'] > CATALOG_TTL:
            _catalog['files'] = scan_catalog()
            _catalog['at'] = time.time()
        return _catalog['files']


def parse_tickers(text):
    """
    The tickers named in a URL segment such as "aa,spy", or None if any is
    unknown or there are too many. Only names in the catalog get through, so a
    URL can never point the server at an arbitrary file.
    """
    tickers = list(dict.fromkeys(t.strip().upper() for t in text.split(',') if t.strip()))
    files = catalog()
    if not tickers or len(tickers) > MAX_TICKERS or any(t not in files for t in tickers):
        return None
    return tickers


# --- Chart pages, built on demand ---------------------------------------------

def nav_link():
    return topbar(link=("←  New chart", "/"))


def build_chart_app(tickers, prefix):
    files = catalog()
    loaded = []
    for ticker in tickers:
        kind, path = files[ticker]
        daily = kind == 'rate'
        df = read_rates_file(path) if daily else read_stock_file(path)
        if df.empty:
            raise ValueError(f"{ticker} has no data")
        loaded.append((ticker, df, daily))
    kwargs = dict(interval=AUTO, nav=nav_link(),
                  routes_pathname_prefix=prefix, requests_pathname_prefix=prefix)
    badges = [KIND_BADGES[files[ticker][0]] for ticker in tickers]
    if len(loaded) == 1:
        ticker, df, daily = loaded[0]
        return create_app(ticker, df, daily=daily, badge=badges[0], **kwargs)
    return create_multi_app([Series(*item, badge=badge) for item, badge in zip(loaded, badges)],
                            **kwargs)


class ChartPages:
    """
    Least-recently-used cache of built chart pages, keyed by ticker list. A page
    is rebuilt when one of its data files has changed since it was built.
    """

    def __init__(self, limit):
        self.limit = limit
        self.pages = OrderedDict()       # key -> (app, file mtimes)
        self.lock = threading.Lock()
        self.building = {}               # key -> lock, so one page is built once

    def get(self, tickers):
        key = ','.join(tickers)
        files = catalog()
        mtimes = tuple(os.path.getmtime(files[t][1]) for t in tickers)
        with self.lock:
            cached = self.pages.get(key)
            if cached and cached[1] == mtimes:
                self.pages.move_to_end(key)
                return cached[0]
            build_lock = self.building.setdefault(key, threading.Lock())
        with build_lock:
            with self.lock:
                cached = self.pages.get(key)
                if cached and cached[1] == mtimes:
                    return cached[0]
            print(f"Building chart page for {key}", flush=True)
            app = build_chart_app(tickers, f"/chart/{key}/")
            with self.lock:
                self.pages[key] = (app, mtimes)
                self.pages.move_to_end(key)
                while len(self.pages) > self.limit:
                    dropped, _ = self.pages.popitem(last=False)
                    print(f"Dropped {dropped} from memory", flush=True)
            return app


# --- The picker page -----------------------------------------------------------

def candle_field_svg(seed=7, count=72, width=1440, height=560):
    """
    A decorative strip of candles for the landing page's backdrop, as an SVG
    data URI. The walk is pulled back to where it started so two copies side by
    side join without a jump, which lets the strip scroll forever.
    """
    rng = random.Random(seed)
    closes, price = [], 0.0
    for _ in range(count):
        price += rng.gauss(0.15, 1.0)
        closes.append(price)
    drift = closes[-1] / count
    closes = [c - drift * (i + 1) for i, c in enumerate(closes)]
    opens = [closes[-1]] + closes[:-1]
    highs = [max(o, c) + abs(rng.gauss(0, 0.5)) for o, c in zip(opens, closes)]
    lows = [min(o, c) - abs(rng.gauss(0, 0.5)) for o, c in zip(opens, closes)]
    top, bottom = max(highs), min(lows)

    def y(v):
        return 30 + (top - v) / (top - bottom) * (height - 60)

    step = width / count
    parts = []
    for i, (o, h, l, c) in enumerate(zip(opens, highs, lows, closes)):
        x = i * step + step / 2
        color = (UP_COLOR if c >= o else DOWN_COLOR).replace('#', '%23')
        body_top, body_h = y(max(o, c)), max(abs(y(o) - y(c)), 2)
        parts.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{y(h):.1f}' y2='{y(l):.1f}' "
                     f"stroke='{color}' stroke-width='1.5' opacity='0.55'/>"
                     f"<rect x='{x - step * 0.3:.1f}' y='{body_top:.1f}' width='{step * 0.6:.1f}' "
                     f"height='{body_h:.1f}' rx='2' fill='{color}' opacity='0.42'/>")
    return ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' "
            f"viewBox='0 0 {width} {height}' preserveAspectRatio='none'>{''.join(parts)}</svg>")


CANDLE_FIELD = candle_field_svg()


def chip(ticker, kind):
    return html.Button([ticker, html.Span(KIND_BADGES[kind], className=f'kind kind-{kind}')],
                       id={'type': 'chip', 'index': ticker}, className='chip',
                       title=f"Add {ticker} to the chart")


def combo_card(tickers, heading, blurb, files):
    colors = [UP_COLOR] + OVERLAY_COLORS
    return html.A([
        html.Div([html.Span(t, className='tick',
                            style={'color': colors[i], 'borderColor': faded(colors[i], 0.5),
                                   'background': faded(colors[i], 0.1)})
                  for i, t in enumerate(tickers)], className='combo-tickers'),
        html.H3(heading),
        html.P(blurb),
        html.Span("Open chart →", className='go'),
    ], href=f"/chart/{','.join(tickers)}/", className='combo',
       style={'--glow': faded(colors[1], 0.3)})


def line_icon(paths):
    """
    A small stroked icon as an SVG data URI, so it looks the same everywhere
    (emoji depend on the visitor's fonts).
    """
    return ("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' "
            "fill='none' stroke='%2322d3ee' stroke-width='1.8' stroke-linecap='round' "
            f"stroke-linejoin='round'>{paths}</svg>")


ICON_RESIZE = line_icon("<path d='M6 4v16M12 7v10M18 10v4'/><rect x='4.5' y='8' width='3' height='6' rx='.6'/>"
                        "<rect x='10.5' y='9.5' width='3' height='5' rx='.6'/><rect x='16.5' y='11' width='3' height='2' rx='.6'/>")
ICON_PAN = line_icon("<path d='M3 12h18M3 12l3-3M3 12l3 3M21 12l-3-3M21 12l-3 3'/><circle cx='12' cy='12' r='2.5'/>")
ICON_LAYERS = line_icon("<path d='M12 3l9 5-9 5-9-5 9-5z'/><path d='M3 13l9 5 9-5'/>")
ICON_RATE = line_icon("<path d='M4 19h16'/><path d='M5 15l4-4 3 3 7-7'/><path d='M15 7h4v4'/>")


def feature(icon, heading, text):
    return html.Div([html.Div(html.Img(src=icon, width=24, height=24, alt=""), className='icon'),
                     html.H3(heading), html.P(text)], className='feature')


def create_picker_app():
    app = make_dash(__name__, "Candle Charts · every ticker, every minute")

    def layout():
        files = catalog()
        options = [{'label': f"{t}  ·  {KIND_LABELS[kind]}", 'value': t}
                   for t, (kind, _) in sorted(files.items())]
        counts = {kind: 0 for kind in KIND_LABELS}
        for kind, _ in files.values():
            counts[kind] += 1
        picks = [chip(t, files[t][0]) for t in QUICK_PICKS if t in files]
        combos = [combo_card(tickers, heading, blurb, files) for tickers, heading, blurb in COMBOS
                  if all(t in files for t in tickers)]

        def stat(value, label):
            return html.Div([html.Div(value, className='stat-value'),
                             html.Div(label, className='stat-label')], className='stat')

        return html.Div([
            topbar(),
            html.Div([
                html.Div(className='grid-glow'),
                html.Div(html.Div([html.Img(src=CANDLE_FIELD, alt=""),
                                   html.Img(src=CANDLE_FIELD, alt="")], className='strip'),
                         className='candle-field'),
                html.Main([
                    html.Section([
                        html.Div([html.Span(className='pulse'),
                                  f"{len(files):,} tickers ready to chart"],
                                 className='eyebrow rise d1'),
                        html.Div([
                            html.Img(src='/assets/apple-touch-icon.png', width=40, height=40, alt=""),
                            html.Div([html.B("Get the app"),
                                      html.Span(["Tap ", html.Span("Share", className='share-glyph'),
                                                 " then ", html.B("Add to Home Screen"), "."])]),
                            html.Button("×", className='install-close', title="Dismiss"),
                        ], className='install-hint rise d2'),
                        html.H1(["Every candle.", html.Br(),
                                 html.Span("Every minute.", className='shine')],
                                className='rise d2'),
                        html.P("Minute-by-minute price history for stocks, ETFs and Treasury "
                               "rates. Pan through years, zoom into a single morning, and "
                               "stack up to four tickers on one chart.",
                               className='lede rise d3'),
                        html.Div([
                            stat(f"{counts['stock']:,}", "Stocks"),
                            stat(f"{counts['etf']:,}", "ETFs"),
                            stat("1 min", "Resolution"),
                            stat(f"{MAX_TICKERS}×", "Overlay"),
                        ], className='stats rise d3'),

                        html.Div([
                            html.Div([
                                dcc.Dropdown(id='tickers', options=options, multi=True,
                                             placeholder="Search a ticker: AAPL, SPY, DGS10…"),
                                html.Button(["Show chart", html.Span("→")], id='show',
                                            disabled=True, className='btn-primary'),
                            ], className='search-row'),
                            html.Div([
                                html.Span(id='limit-note',
                                          children=f"Pick 1 ticker, or up to {MAX_TICKERS} "
                                                   "to overlay them. The first sets the price scale."),
                                html.Span(["Tip: ", html.Kbd("scroll"), " to zoom, ",
                                           html.Kbd("drag"), " to pan"], className='tip-pointer'),
                                html.Span(["Tip: ", html.Kbd("drag"), " to pan, ",
                                           html.Kbd("double-tap"), " to see it all"],
                                          className='tip-touch'),
                            ], className='search-help'),
                        ], className='search-card rise d4'),

                        html.Div([html.Div("Popular", className='chips-label'), *picks],
                                 className='chips rise d5') if picks else None,
                    ], className='hero'),

                    html.Section([
                        html.Div([html.H2("Start with a story"),
                                  html.P("One click opens a ready-made overlay.")],
                                 className='section-head'),
                        html.Div(combos, className='combos'),
                    ], className='section rise d6') if combos else None,

                    html.Section([
                        html.Div([html.H2("Built for looking closely"),
                                  html.P("Fast on years of one-minute bars.")],
                                 className='section-head'),
                        html.Div([
                            feature(ICON_RESIZE, "Candles that resize themselves",
                                    "Zoom out and minutes become hours, days, then weeks. "
                                    "Always about 400 candles on screen, so it stays quick."),
                            feature(ICON_PAN, "Pan years, zoom to a morning",
                                    "Drag to move through time, scroll to zoom, or draw a box "
                                    "and zoom straight into it."),
                            feature(ICON_LAYERS, "Overlay up to four",
                                    "Each ticker gets its own colour and scale, plus its own "
                                    "full chart below, all on one time window."),
                            feature(ICON_RATE, "Rates next to prices",
                                    "Put the 10-year Treasury yield right on top of any stock "
                                    "or ETF to see how they moved together."),
                        ], className='features'),
                    ], className='section'),

                    html.Footer("Charts are built from data on this server. "
                                "Large histories such as SPY can take up to half a minute "
                                "to open the first time.", className='footer'),
                ], className='landing-main'),
            ], className='landing'),
            dcc.Location(id='go', refresh=True),
        ])

    app.layout = layout

    @app.callback(
        Output('tickers', 'value'),
        Input({'type': 'chip', 'index': ALL}, 'n_clicks'),
        State('tickers', 'value'),
        prevent_initial_call=True,
    )
    def add_pick(clicks, tickers):
        if not isinstance(ctx.triggered_id, dict) or not any(clicks):
            return no_update
        tickers = list(tickers or [])
        ticker = ctx.triggered_id['index']
        if ticker in tickers or len(tickers) >= MAX_TICKERS:
            return no_update
        return tickers + [ticker]

    @app.callback(
        Output('show', 'disabled'),
        Output('limit-note', 'children'),
        Output('limit-note', 'className'),
        Input('tickers', 'value'),
        prevent_initial_call=True,
    )
    def check(tickers):
        tickers = tickers or []
        if len(tickers) > MAX_TICKERS:
            return True, f"At most {MAX_TICKERS} tickers on one chart.", 'warn'
        if not tickers:
            return True, (f"Pick 1 ticker, or up to {MAX_TICKERS} to overlay them. "
                          "The first sets the price scale."), ''
        if len(tickers) == 1:
            return False, f"{tickers[0]} on its own chart. Add more to overlay them.", ''
        return False, (f"{tickers[0]} sets the price scale; {', '.join(tickers[1:])} "
                       f"overlaid · {len(tickers)}/{MAX_TICKERS}"), ''

    @app.callback(
        Output('go', 'href'),
        Input('show', 'n_clicks'),
        State('tickers', 'value'),
        prevent_initial_call=True,
    )
    def go(_clicks, tickers):
        if not tickers or len(tickers) > MAX_TICKERS:
            return no_update
        return f"/chart/{quote(','.join(tickers), safe=',')}/"

    return app


# --- Routing -------------------------------------------------------------------

def make_site():
    picker = create_picker_app().server
    pages = ChartPages(MAX_CACHED_PAGES)

    def respond(start_response, status, body):
        page = ("<!doctype html><meta charset=utf-8>"
                "<meta name=viewport content='width=device-width,initial-scale=1,viewport-fit=cover'>"
                "<meta name=theme-color content='#070b14'>"
                "<meta name=apple-mobile-web-app-capable content=yes>"
                "<meta name=apple-mobile-web-app-status-bar-style content=black-translucent>"
                "<link rel=apple-touch-icon href='/assets/apple-touch-icon.png'>"
                "<title>Candle Charts</title><link rel=stylesheet href='/assets/theme.css'>"
                f"<body><div class=message>{body}"
                "<a class=btn-primary href='/'>Back to the ticker picker</a></div>").encode()
        start_response(status, [('Content-Type', 'text/html; charset=utf-8'),
                                ('Content-Length', str(len(page)))])
        return [page]

    def site(environ, start_response):
        path = environ.get('PATH_INFO', '/')
        if not path.startswith('/chart/'):
            return picker(environ, start_response)
        segment, _, rest = path[len('/chart/'):].partition('/')
        tickers = parse_tickers(segment)
        if tickers is None:
            return respond(start_response, '404 Not Found',
                           f"<h1>No data for “{htmltext.escape(segment[:60])}”</h1>"
                           f"<p>Pick up to {MAX_TICKERS} tickers from the list.</p>")
        canonical = ','.join(tickers)
        if segment != canonical or (not rest and not path.endswith('/')):
            start_response('302 Found', [('Location', f"/chart/{canonical}/{rest}")])
            return [b""]
        try:
            app = pages.get(tickers)
        except Exception as exc:
            print(f"Could not build {canonical}: {exc!r}", flush=True)
            return respond(start_response, '500 Internal Server Error',
                           f"<h1>Could not load {canonical}</h1>"
                           "<p>Something went wrong reading its data. Try another ticker.</p>")
        return app.server(environ, start_response)

    return site


def main():
    parser = argparse.ArgumentParser(description='Candle charts website with a ticker picker.')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8050)
    parser.add_argument('--dev', action='store_true',
                        help='Use the werkzeug development server instead of waitress')
    args = parser.parse_args()

    print(f"{len(catalog()):,} tickers available", flush=True)
    site = make_site()
    print(f"Serving at http://{args.host}:{args.port}", flush=True)
    if args.dev:
        from werkzeug.serving import run_simple
        run_simple(args.host, args.port, site, threaded=True)
    else:
        from waitress import serve
        serve(site, host=args.host, port=args.port, threads=8)


if __name__ == "__main__":
    main()
