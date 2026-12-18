/* Pinch to zoom and swipe to move through time, for the charts on a phone.

   Plotly has no pinch zoom, and on an iPhone a pinch would zoom the whole page
   instead. On a phone the server turns Plotly's own gestures off and marks the
   chart's card with .phone-chart; this takes over there:

     two fingers       zoom the time axis around the point between them, a bit
                       slower than the fingers move, and move with them
     one finger across move through time
     one finger up/down scroll the page as usual (left to the browser)

   While the fingers are down the chart is redrawn here, with the price scale
   fitted to the candles in view, and the server is not told. When they lift,
   the final range goes to the server once, which swaps in finer or coarser
   candles if the zoom has gone far enough to need them. */
(function () {
  'use strict';

  var PINCH_DAMPING = 0.65;  // under 1: the chart zooms slower than the fingers
  var MIN_CANDLES = 8;       // closest zoom: about this many candles across
  var SWIPE_START = 8;       // px a finger moves before a swipe is decided
  var Y_PAD = 0.06;          // room above and below the candles

  var g = null;              // the gesture in progress
  var frame = 0;

  function chartFor(target) {
    var card = target && target.closest && target.closest('.phone-chart');
    if (!card) return null;
    var gd = card.querySelector('.js-plotly-plot');
    return gd && gd._fullLayout && gd._fullLayout.xaxis && window.Plotly ? gd : null;
  }

  function xaxis(gd) { return gd._fullLayout.xaxis; }

  // Finger position in the plot area, in px from its left edge
  function plotX(gd, clientX) {
    return clientX - gd.getBoundingClientRect().left - xaxis(gd)._offset;
  }

  // Traces as Plotly decoded them (the figure's numbers arrive base64-packed)
  function traces(gd) { return gd._fullData || []; }

  // A trace's x values as numbers, cached on the figure's own trace object,
  // which Dash replaces when the server sends a new figure
  function times(gd, trace) {
    var src = gd.data[trace.index] || trace;
    if (!src._ccTimes) {
      var ax = xaxis(gd), xs = trace.x || [], out = new Array(xs.length);
      for (var i = 0; i < xs.length; i++) out[i] = ax.d2l(xs[i]);
      src._ccTimes = out;
    }
    return src._ccTimes;
  }

  function firstAtOrAfter(arr, v) {
    var lo = 0, hi = arr.length;
    while (lo < hi) { var mid = (lo + hi) >> 1; if (arr[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
  }

  // Price (and volume) ranges that fit what is visible between lo and hi
  function fittedY(gd, lo, hi) {
    var ext = {};
    traces(gd).forEach(function (trace) {
      if (trace.visible !== true || !trace.x) return;
      var ts = times(gd, trace);
      var a = firstAtOrAfter(ts, lo), b = firstAtOrAfter(ts, hi);
      if (b <= a) return;
      var key = 'yaxis' + ((trace.yaxis || 'y').slice(1));
      var e = ext[key] || (ext[key] = { min: Infinity, max: -Infinity, bars: false });
      for (var i = a; i < b; i++) {
        if (trace.type === 'candlestick') {
          if (trace.low[i] < e.min) e.min = trace.low[i];
          if (trace.high[i] > e.max) e.max = trace.high[i];
        } else if (trace.type === 'bar') {
          var hasBase = trace.base !== undefined && trace.base !== null;
          var base = hasBase ? (trace.base.length !== undefined ? trace.base[i] : trace.base) : 0;
          var top = base + trace.y[i];
          if (!hasBase) e.bars = true;
          if (Math.min(base, top) < e.min) e.min = Math.min(base, top);
          if (Math.max(base, top) > e.max) e.max = Math.max(base, top);
        }
      }
    });
    var update = {};
    Object.keys(ext).forEach(function (key) {
      var e = ext[key];
      if (!isFinite(e.min) || !isFinite(e.max)) return;
      if (e.bars) {                       // volume: from zero up
        update[key + '.range'] = [0, e.max * 1.08 || 1];
      } else {
        var pad = (e.max - e.min) * Y_PAD || Math.abs(e.max) * 0.001 || 0.01;
        update[key + '.range'] = [e.min - pad, e.max + pad];
      }
    });
    return update;
  }

  // The primary trace's candles: how many are in view, how far they reach
  function primary(gd) {
    var all = traces(gd);
    for (var i = 0; i < all.length; i++) {
      if (all[i].type === 'candlestick') return times(gd, all[i]);
    }
    return all.length ? times(gd, all[0]) : [];
  }

  // Redraw with the time axis at lo..hi. Plotly may announce the change a
  // moment later, so gd._ccQuiet stays on for the whole gesture and is only
  // turned off for the last redraw, the one the server should hear about
  function apply(gd, lo, hi, tell) {
    var ax = xaxis(gd);
    var update = fittedY(gd, lo, hi);
    update['xaxis.range'] = [ax.l2r(lo), ax.l2r(hi)];
    update['xaxis.autorange'] = false;
    // Marks the gesture's last redraw for the server, which then always sends
    // the figure back: otherwise the chart would redraw its old figure, and
    // the old range with it, when the server has nothing new to add
    if (tell) update.meta = { touch: Date.now() };
    gd._ccQuiet = !tell;
    window.Plotly.relayout(gd, update);
  }

  // While the fingers are down, keep each redraw from reaching Dash (and so
  // the server); dcc.Graph hears about range changes through this event
  function quieten(gd) {
    if (gd.emit && !gd.emit._cc) {
      var emit = gd.emit;
      gd.emit = function (name) {
        if (gd._ccQuiet && name === 'plotly_relayout') return;
        return emit.apply(this, arguments);
      };
      gd.emit._cc = true;
    }
  }

  // Nights, weekends and holidays are hidden on the time axis, so the
  // gesture works in candles rather than clock time: position k.f means
  // fraction f of the way through candle k. Plotly's own pixel-to-time
  // conversion cannot do this, as it only knows the gaps inside the view.
  function candleWidth(ts) {
    if (ts._ccWidth === undefined) {
      var gaps = [];
      for (var i = 1; i < ts.length; i++) gaps.push(ts[i] - ts[i - 1]);
      gaps.sort(function (a, b) { return a - b; });
      ts._ccWidth = gaps.length ? gaps[gaps.length >> 1] : 60000;
    }
    return ts._ccWidth;
  }

  function toCandles(ts, t) {
    var n = ts.length, w = candleWidth(ts);
    if (!n) return 0;
    if (t <= ts[0]) return (t - ts[0]) / w;
    if (t >= ts[n - 1]) return n - 1 + (t - ts[n - 1]) / w;
    var i = firstAtOrAfter(ts, t) - 1;
    if (ts[i + 1] === t) return i + 1;
    // Inside a hidden gap after candle i counts as the start of the next one
    return i + Math.min((t - ts[i]) / w, 1);
  }

  function toTime(ts, k) {
    var n = ts.length, w = candleWidth(ts);
    if (k <= 0) return ts[0] + k * w;
    if (k >= n - 1) return ts[n - 1] + (k - (n - 1)) * w;
    var i = Math.floor(k);
    return ts[i] + (k - i) * w;
  }

  function step() {
    frame = 0;
    if (!g) return;
    var gd = g.gd, len = xaxis(gd)._length;
    var t = g.touches;

    var scale = 1, mid, shift;
    if (t.length >= 2) {
      var dist = Math.abs(t[0].clientX - t[1].clientX) + Math.abs(t[0].clientY - t[1].clientY) * 0.25;
      var midX = plotX(gd, (t[0].clientX + t[1].clientX) / 2);
      if (g.lastDist) scale = Math.pow(dist / g.lastDist, PINCH_DAMPING);
      shift = g.lastMid === null ? 0 : midX - g.lastMid;
      mid = midX;
      g.lastDist = dist;
      g.lastMid = midX;
    } else {
      var x = plotX(gd, t[0].clientX);
      shift = x - g.lastX;
      mid = x;
      g.lastX = x;
    }
    if (scale === 1 && shift === 0) return;

    var ts = g.ts, span = g.hi - g.lo, last = ts.length - 1;
    var newSpan = span / scale;
    // Stop zooming in at a few candles across, and out at what is loaded:
    // past the loaded candles the hidden gaps are unknown, so a gesture stays
    // inside them, and the server loads more around the view when it ends
    if (newSpan < MIN_CANDLES) newSpan = Math.min(span, MIN_CANDLES);
    if (newSpan > last) newSpan = Math.max(Math.min(span, last), Math.min(newSpan, last));

    // The candle under the fingers stays under them, and follows them sideways
    var under = g.lo + (mid / len) * span;
    var lo = under - (mid / len) * newSpan - (shift / len) * newSpan;
    lo = Math.max(Math.min(lo, last - newSpan), Math.min(0, g.lo));
    g.lo = lo;
    g.hi = lo + newSpan;
    g.moved = true;
    apply(gd, toTime(ts, g.lo), toTime(ts, g.hi), false);
  }

  function schedule() { if (!frame) frame = requestAnimationFrame(step); }

  function onStart(e) {
    var gd = chartFor(e.target);
    if (!gd) return;
    if (!g || g.gd !== gd) {
      var ts = primary(gd), r = xaxis(gd).range.map(xaxis(gd).r2l);
      if (ts.length < 2) return;
      g = { gd: gd, mode: null, moved: false, startX: 0, startY: 0,
            lastX: 0, lastDist: 0, lastMid: null, touches: e.touches,
            ts: ts, lo: toCandles(ts, r[0]), hi: toCandles(ts, r[1]) };
      quieten(gd);
      gd._ccQuiet = true;
    }
    g.touches = e.touches;
    if (e.touches.length >= 2) {
      g.mode = 'pinch';
      g.lastDist = 0;
      g.lastMid = null;
      if (window.Plotly.Fx) window.Plotly.Fx.unhover(gd);
      e.preventDefault();
    } else if (!g.mode) {
      g.startX = e.touches[0].clientX;
      g.startY = e.touches[0].clientY;
      g.lastX = plotX(gd, g.startX);
    }
  }

  function onMove(e) {
    if (!g) return;
    g.touches = e.touches;
    if (g.mode === null && e.touches.length === 1) {
      var dx = e.touches[0].clientX - g.startX, dy = e.touches[0].clientY - g.startY;
      if (Math.abs(dx) < SWIPE_START && Math.abs(dy) < SWIPE_START) return;
      if (Math.abs(dy) > Math.abs(dx)) {                       // a scroll: the page's
        g.gd._ccQuiet = false;
        g = null;
        return;
      }
      g.mode = 'swipe';
      g.lastX = plotX(g.gd, e.touches[0].clientX);
      if (window.Plotly.Fx) window.Plotly.Fx.unhover(g.gd);
    }
    if (!g.mode) return;
    if (e.cancelable) e.preventDefault();
    e.stopPropagation();
    schedule();
  }

  function onEnd(e) {
    if (!g) return;
    if (e.touches.length > 0) {
      // One finger of a pinch lifted: carry on as a swipe with the other
      g.touches = e.touches;
      g.mode = 'swipe';
      g.lastX = plotX(g.gd, e.touches[0].clientX);
      return;
    }
    var done = g;
    g = null;
    if (frame) { cancelAnimationFrame(frame); frame = 0; }
    if (done.mode) e.stopPropagation();
    done.gd._ccQuiet = false;
    if (done.moved) {
      // Tell the server where the view ended up, once
      apply(done.gd, toTime(done.ts, done.lo), toTime(done.ts, done.hi), true);
    }
  }

  // Capture phase on the document, so this sees the touches before Plotly
  var opts = { capture: true, passive: false };
  document.addEventListener('touchstart', onStart, opts);
  document.addEventListener('touchmove', onMove, opts);
  document.addEventListener('touchend', onEnd, opts);
  document.addEventListener('touchcancel', onEnd, opts);
  // Safari's own pinch gesture: keep it off the charts so the page stays put
  document.addEventListener('gesturestart', function (e) {
    if (chartFor(e.target)) e.preventDefault();
  }, opts);
})();
