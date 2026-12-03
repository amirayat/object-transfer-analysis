(function () {
  'use strict';

  const DATA = window.DEMO_DATA;
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const SPLIT_LABEL = { development: 'Development', held_out: 'Held-out' };
  const $ = (id) => document.getElementById(id);

  function el(tag, props, children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (key === 'text') node.textContent = value;
      else if (key === 'class') node.className = value;
      else node.setAttribute(key, value);
    }
    for (const child of children || []) node.append(child);
    return node;
  }

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, String(value));
    if (text !== undefined) node.textContent = text;
    return node;
  }

  const num = (x, digits = 3) => (x === null || x === undefined ? 'n/a' : Number(x).toFixed(digits));
  const sec = (x) => `${Number(x).toFixed(2)} s`;

  function renderSummary() {
    const box = $('summary');
    box.replaceChildren();
    for (const split of ['development', 'held_out']) {
      const s = DATA.summary[split];
      const gtTotal = s.TP + s.FN;
      const title = split === 'development'
        ? `Development (${s.clips} clips)`
        : `Held-out (${s.clips} clips, run once)`;
      box.append(el('article', { class: 'card' }, [
        el('h3', { text: title }),
        el('p', { class: 'big', text: `F1 ${num(s.f1)}` }),
        el('p', { text: `Precision ${num(s.precision)}` }),
        el('p', { text: `Recall ${num(s.recall)} (${s.TP} of ${gtTotal} ground-truth events matched)` }),
        el('p', { text: `TP ${s.TP} · FP ${s.FP} · FN ${s.FN}` }),
        el('p', { text: `Mean midpoint error on matched events: ${num(s.mean_abs_midpoint_error_sec)} s` }),
      ]));
    }
  }

  function renderFilters() {
    const scenarioSelect = $('filter-scenario');
    const scenarios = [...new Set(DATA.clips.map((c) => c.scenario))].sort();
    for (const scenario of scenarios) {
      scenarioSelect.append(el('option', { value: scenario, text: scenario }));
    }
    $('filter-split').addEventListener('change', renderTable);
    scenarioSelect.addEventListener('change', renderTable);
  }

  function renderTable() {
    const split = $('filter-split').value;
    const scenario = $('filter-scenario').value;
    const body = $('clip-rows');
    body.replaceChildren();
    for (const clip of DATA.clips) {
      if ((split && clip.split !== split) || (scenario && clip.scenario !== scenario)) continue;
      const m = clip.metrics;
      const row = el('tr', { class: 'clickable', tabindex: '0' }, [
        el('td', { text: clip.video_id }),
        el('td', { text: SPLIT_LABEL[clip.split] }),
        el('td', { text: clip.scenario }),
        el('td', { text: String(clip.gt.events.length) }),
        el('td', { text: String(clip.pred.events.length) }),
        el('td', { text: String(m.TP) }),
        el('td', { text: String(m.FP) }),
        el('td', { text: String(m.FN) }),
        el('td', { text: num(m.mean_abs_midpoint_error_sec) }),
      ]);
      const open = () => {
        location.hash = clip.video_id;
        $('detail').scrollIntoView({ behavior: 'smooth' });
      };
      row.addEventListener('click', open);
      row.addEventListener('keydown', (ev) => {
        if (ev.key === 'Enter') open();
      });
      body.append(row);
    }
  }

  function dataTable(headers, rows) {
    const head = el('tr', {}, headers.map((h) => el('th', { text: h })));
    const body = rows.length
      ? rows.map((cells) => el('tr', {}, cells.map((c) => el('td', { text: String(c) }))))
      : [el('tr', {}, [el('td', { text: 'None', colspan: String(headers.length) })])];
    return el('table', { class: 'data' }, [el('thead', {}, [head]), el('tbody', {}, body)]);
  }

  function setVideo(id, src) {
    const video = $(id);
    if (video.getAttribute('src') !== src) {
      video.setAttribute('src', src);
      video.load();
    }
  }

  function seekVideos(t) {
    for (const id of ['v-tracked', 'v-poss']) {
      $(id).currentTime = Math.max(0, t);
    }
  }

  function renderTimeline(clip) {
    const host = $('timeline');
    host.replaceChildren();

    const rows = [
      {
        label: 'GT events',
        cls: 'gt-event',
        items: clip.gt.events.map((e) => ({
          start: e.start_sec,
          end: e.end_sec,
          title: `GT ${e.event_type} ${e.object_id}: ${e.from_person_id} to ${e.to_person_id}`,
        })),
      },
      {
        label: 'Predicted events',
        cls: 'pred-event',
        items: clip.pred.events.map((e) => ({
          start: e.start_time_sec,
          end: e.end_time_sec,
          title: `Predicted ${e.event_type} ${e.object_id}: ${e.from_person_id} to ${e.to_person_id} (confidence ${num(e.confidence, 2)})`,
        })),
      },
    ];

    for (const object of clip.gt.objects) {
      rows.push({
        label: `GT ${object.object_id} possession`,
        cls: 'gt-poss',
        items: clip.gt.possession_intervals
          .filter((p) => p.object_id === object.object_id)
          .map((p) => ({
            start: p.start_sec,
            end: p.end_sec,
            status: p.status,
            title: `GT ${object.object_id} ${p.status}${p.holder_id ? ` (${p.holder_id})` : ''}`,
          })),
      });
    }

    for (const object of clip.pred.objects) {
      rows.push({
        label: `Pred ${object.object_id} possession`,
        cls: 'pred-poss',
        items: object.possession_intervals.map((p) => ({
          start: p.start_sec,
          end: p.end_sec,
          status: p.status,
          title: `Predicted ${object.object_id} ${p.status}${p.holder_id ? ` (${p.holder_id})` : ''}`,
        })),
      });
    }

    const allItems = rows.flatMap((r) => r.items);
    const duration = Math.max(1, ...allItems.map((i) => Number(i.end))) + 0.25;

    const W = 960;
    const LEFT = 220;
    const RIGHT = 16;
    const TOP = 24;
    const ROW = 28;
    const BAR = 16;
    const H = TOP + rows.length * ROW + 8;
    const x = (t) => LEFT + (Number(t) / duration) * (W - LEFT - RIGHT);

    const svg = svgEl('svg', {
      viewBox: `0 0 ${W} ${H}`,
      class: 'timeline',
      role: 'img',
      'aria-label': `Timeline for ${clip.video_id}`,
    });

    for (let t = 0; t <= Math.ceil(duration); t += 1) {
      svg.append(svgEl('line', { x1: x(t), x2: x(t), y1: TOP - 4, y2: H - 4, class: 'tick' }));
      svg.append(svgEl('text', { x: x(t), y: TOP - 8, 'text-anchor': 'middle', class: 'tick-label' }, `${t}s`));
    }

    rows.forEach((row, index) => {
      const y = TOP + index * ROW;
      svg.append(svgEl('text', { x: 4, y: y + BAR - 2 }, row.label));
      for (const item of row.items) {
        const unknown = item.status === 'UNKNOWN';
        const bar = svgEl('rect', {
          x: x(item.start),
          y: y + 2,
          width: Math.max(2, x(item.end) - x(item.start)),
          height: BAR,
          class: `bar ${row.cls}${unknown ? ' unknown' : ''}`,
        });
        bar.append(svgEl('title', {}, item.title));
        svg.append(bar);
      }
    });

    svg.addEventListener('click', (ev) => {
      const box = svg.getBoundingClientRect();
      const px = ((ev.clientX - box.left) / box.width) * W;
      seekVideos(((px - LEFT) / (W - LEFT - RIGHT)) * duration);
    });

    host.append(svg);
  }

  function renderDetail(clip) {
    $('detail').hidden = false;
    $('detail-title').textContent = `${clip.video_id} (${SPLIT_LABEL[clip.split]}, ${clip.scenario})`;

    const m = clip.metrics;
    $('clip-metrics').textContent =
      `TP ${m.TP} · FP ${m.FP} · FN ${m.FN}. Mean midpoint error ${m.mean_abs_midpoint_error_sec === null || m.mean_abs_midpoint_error_sec === undefined ? 'n/a (no matched events)' : num(m.mean_abs_midpoint_error_sec) + ' s'}. ` +
      'Scoring uses event type and timing only.';
    $('clip-notes').textContent = clip.gt.notes ? `Annotation note: ${clip.gt.notes}` : 'No annotation note.';
    $('disclosure-1606').hidden = clip.video_id !== 'IMG_1606';

    setVideo('v-tracked', clip.videos.tracked);
    setVideo('v-poss', clip.videos.possession_preview);
    renderTimeline(clip);

    $('gt-events').replaceChildren(dataTable(
      ['Type', 'Object', 'From to', 'Time'],
      clip.gt.events.map((e) => [
        e.event_type,
        e.object_id,
        `${e.from_person_id} to ${e.to_person_id}`,
        `${sec(e.start_sec)} to ${sec(e.end_sec)}`,
      ]),
    ));
    $('pred-events').replaceChildren(dataTable(
      ['Type', 'Object', 'From to', 'Time', 'Confidence', 'Status'],
      clip.pred.events.map((e) => [
        e.event_type,
        e.object_id,
        `${e.from_person_id} to ${e.to_person_id}`,
        `${sec(e.start_time_sec)} to ${sec(e.end_time_sec)}`,
        num(e.confidence, 2),
        e.validation_status,
      ]),
    ));

    $('raw-json').textContent = JSON.stringify(
      { ground_truth_events: clip.gt.events, predicted_events: clip.pred.events },
      null,
      2,
    );
  }

  function route() {
    const id = decodeURIComponent(location.hash.replace(/^#/, ''));
    const clip = DATA.clips.find((c) => c.video_id === id);
    if (clip) {
      renderDetail(clip);
    } else {
      $('detail').hidden = true;
    }
  }

  $('tol').textContent = DATA.match_tolerance_sec;
  $('config').textContent = DATA.config;
  $('settings').textContent = JSON.stringify(DATA.settings);
  renderSummary();
  renderFilters();
  renderTable();
  window.addEventListener('hashchange', route);
  route();
})();
