// Data-driven visuals of the problem section (hero image, ID parts, top view).
const NS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
};

function centroid(pts) {
  const n = pts.length;
  return pts.reduce(([x, y], [a, b]) => [x + a / n, y + b / n], [0, 0]);
}

function heroImage(data) {
  const img = document.getElementById('hero-img');
  const svg = document.getElementById('hero-svg');
  img.src = data.image.src;
  svg.setAttribute('viewBox', `0 0 ${data.image.width} ${data.image.height}`);
  const r = data.image.width / 60;
  data.records.filter(rec => rec.outline_px.length).forEach((rec, i) => {
    const [cx, cy] = centroid(rec.outline_px);
    const g = el('g', { class: 'qmark', style: `animation-delay:${(i % 7) * 0.35}s` });
    g.append(el('circle', { cx, cy, r }), el('text', { x: cx, y: cy + r * 0.38, 'font-size': r * 1.15 }, '?'));
    svg.append(g);
  });
  document.getElementById('hero-count').textContent = data.gt.length;
}

function idParts(data) {
  const f = data.focus;
  if (!f.iso || f.iso.length !== 11) return;
  document.getElementById('ip-own').textContent = f.iso.slice(0, 3);
  document.getElementById('ip-cat').textContent = f.iso[3];
  document.getElementById('ip-ser').textContent = f.iso.slice(4, 10);
  document.getElementById('ip-chk').textContent = f.iso[10];
  if (f.size_type?.code) document.getElementById('ip-type').textContent = f.size_type.code;

  // the misread shown in "codes are small and worn"
  const read = f.ocr.find(o => o.text.length === 11 && o.text !== f.iso)?.text;
  const fix = f.candidates?.[0]?.edits?.match(/char (\S)->(\S)/);
  if (read && fix) {
    document.getElementById('misread-tag').textContent = `read “${read.slice(0, 4)}”, really “${f.iso.slice(0, 4)}”`;
    document.getElementById('misread-text').textContent =
      `Rust, steep angles and door bars make text recognition misread characters. Here a bar hides half of the ${fix[2]}, so it reads as an ${fix[1]}.`;
  }
}

// Top view: world x is depth from the camera, y runs left to right in the image.
function whereMap(data) {
  const svg = document.getElementById('where-map');
  const foot = (world) => {
    const zmin = Math.min(...world.map(c => c[2]));
    const base = world.filter(c => c[2] - zmin < 0.5).slice(0, 4);
    return base.map(([x, y]) => [y, x]);  // screen x = world y, screen y = world x
  };
  const placed = data.records.filter(r => r.world && r.eval);
  let shapes = placed.map(r => ({ id: r.id, pts: hull(foot(r.world)) }));
  // frame on the main stack: drop units far from the median (a detached stack)
  const cs = shapes.map(sh => centroid(sh.pts));
  const med = (a) => [...a].sort((p, q) => p - q)[Math.floor(a.length / 2)];
  const mc = [med(cs.map(c => c[0])), med(cs.map(c => c[1]))];
  shapes = shapes.filter((sh, i) => Math.hypot(cs[i][0] - mc[0], cs[i][1] - mc[1]) < 20);
  const cam = data.camera ? [data.camera.position[1], data.camera.position[0]] : null;
  const all = shapes.flatMap(sh => sh.pts);
  const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs) - 2, Math.max(...xs) + 2, Math.min(...ys) - 2, Math.max(...ys) + 2];
  const W = 260, H = 120, pad = 10;
  const s = Math.min((W - 2 * pad) / (x1 - x0), (H - 2 * pad - 14) / (y1 - y0));
  const ox = (W - (x1 - x0) * s) / 2, oy = (H - 14 - (y1 - y0) * s) / 2;
  const P = ([x, y]) => [ox + (x - x0) * s, oy + (y - y0) * s];

  for (let gx = Math.ceil(x0 / 10) * 10; gx <= x1; gx += 10) {
    const [a] = P([gx, y0]);
    svg.append(el('line', { x1: a, y1: 0, x2: a, y2: H, class: 'grid' }));
  }
  for (let gy = Math.ceil(y0 / 10) * 10; gy <= y1; gy += 10) {
    const [, b] = P([x0, gy]);
    svg.append(el('line', { x1: 0, y1: b, x2: W, y2: b, class: 'grid' }));
  }
  for (const sh of shapes) {
    const on = sh.id === data.focus.id;
    svg.append(el('polygon', { points: sh.pts.map(P).map(p => p.join(',')).join(' '), class: on ? 'fp on' : 'fp' }));
  }
  if (cam) {
    // camera is usually off the map: an arrow at the bottom edge, with its distance
    const [cx] = P(cam);
    const ax = Math.min(W - 60, Math.max(20, cx));
    const dist = Math.hypot(cam[0] - mc[0], cam[1] - mc[1]);
    svg.append(el('path', { d: `M${ax},${H - 6} l-5,-8 h10 z`, class: 'cam' }));
    svg.append(el('text', { x: ax + 9, y: H - 8, class: 'lbl' }, `camera, ${Math.round(dist)} m this way`));
  }
  const focus = shapes.find(sh => sh.id === data.focus.id);
  const c = data.focus.record.pose?.center_m;
  if (focus && c) {
    const [px, py] = P(centroid(focus.pts));
    svg.append(el('circle', { cx: px, cy: py, r: 3.2, class: 'pin' }));
    // label beside the stack, tied to the pin by a leader line
    const right = P([x1, 0])[0] + 4;
    const toRight = right < W - 78;
    const tx = toRight ? right : P([x0, 0])[0] - 4;
    svg.append(el('line', { x1: px, y1: py, x2: tx, y2: py, class: 'lead' }));
    const t = el('text', { x: toRight ? tx + 3 : tx - 3, y: py - 3, class: 'coord', 'text-anchor': toRight ? 'start' : 'end' });
    t.append(el('tspan', { x: toRight ? tx + 3 : tx - 3, dy: 0 }, `x ${c[0].toFixed(1)} m`));
    t.append(el('tspan', { x: toRight ? tx + 3 : tx - 3, dy: 12 }, `y ${c[1].toFixed(1)} m`));
    svg.append(t);
  }
}

function hull(points) {
  const pts = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [], upper = [];
  for (const p of pts) { while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), p) <= 0) lower.pop(); lower.push(p); }
  for (const p of pts.reverse()) { while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), p) <= 0) upper.pop(); upper.push(p); }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

export function initProblem(data) {
  heroImage(data);
  idParts(data);
  whereMap(data);
}
