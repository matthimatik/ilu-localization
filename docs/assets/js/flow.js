// "How it works" flowchart: one container followed through every step.
// Layout is in a fixed 1280 x 720 design space, scaled to the container width.

const W = 1280, H = 720;
const fmtIso = (c) => c && c.length === 11 ? `${c.slice(0,4)} ${c.slice(4,10)} ${c.slice(10)}` : (c || '');
const IMG = 'assets/img/showcase/';

function identifyBody(f) {
  const read = f.candidates?.[0]?.source === 'repaired'
    ? f.ocr.find(o => o.text.length === 11 && o.text !== f.iso)?.text : null;
  const fix = f.candidates?.[0]?.edits?.match(/(\S+) char (\S)->(\S)/);
  const st = f.size_type;
  return `
    <div class="idf">
      ${read ? `<div class="idf-row"><span class="k">read</span><code class="x">${read}</code><span class="flag bad">✗</span></div>
      <div class="idf-sub">check digit doesn't match</div>
      <div class="idf-row"><span class="k">repair</span><code>${fix ? `${fix[2]} → ${fix[3]}` : 'fix'}</code><span class="idf-sub inline">${fix ? `${fix[1]} letter` : ''}</span></div>` : ''}
      <div class="idf-row"><span class="k">ID</span><code class="ok">${fmtIso(f.iso)}</code><span class="flag ok">✓</span></div>
      ${st ? `<div class="idf-row"><span class="k">type</span><code>${st.code}</code><span class="idf-sub inline">${Math.round(st.length_m / 0.3048)} ft · ${st.height_m} m high</span></div>` : ''}
    </div>`;
}

function liftBody(f) {
  const L = f.size_type?.length_m ?? 12.192;
  return `
    <svg class="iso-box" viewBox="0 0 200 104" aria-hidden="true">
      <g fill="none" stroke-linejoin="round">
        <path d="M30 40 L120 18 L178 34 L88 58 Z" class="top" />
        <path d="M30 40 L88 58 L88 96 L30 78 Z" class="end" />
        <path d="M88 58 L178 34 L178 72 L88 96 Z" class="side" />
      </g>
      <g class="dims">
        <text x="140" y="94">${L.toFixed(2)} m</text>
        <text x="40" y="99">2.44 m</text>
        <text x="4" y="62">${(f.size_type?.height_m ?? 2.59).toFixed(2)}</text>
      </g>
      <g class="pts">
        <circle cx="30" cy="40" r="3"/><circle cx="88" cy="58" r="3"/><circle cx="88" cy="96" r="3"/><circle cx="30" cy="78" r="3"/>
      </g>
    </svg>
    <div class="lift-cap">fit to corners + camera: <b>${f.center_error_m.toFixed(2)} m</b> from truth</div>`;
}

function outputBody(f) {
  const r = f.record;
  const c = r.pose?.center_m;
  return `
    <div class="out-card">
      <div class="out-id">${fmtIso(r.iso_code)}</div>
      <dl>
        <dt>what</dt><dd>${r.size_class} ft ${r.category}</dd>
        <dt>which</dt><dd>ISO 6346 ✓</dd>
        <dt>where</dt><dd>${c ? `${c[0].toFixed(1)}, ${c[1].toFixed(1)}, ${c[2].toFixed(1)} m` : '—'}</dd>
        <dt>sure?</dt><dd>pose ${(r.confidences.pose * 100).toFixed(0)}% · ID ${(r.confidences.ocr * 100).toFixed(0)}%</dd>
      </dl>
    </div>`;
}

function nodes(f) {
  const thumb = (name) => `<img src="${IMG}stage-${name}.jpg" alt="" loading="lazy" />`;
  return [
    { id: 'photo', x: 0, y: 268, w: 172, kind: 'input', title: 'Image', sub: 'one photo, nothing else known', body: thumb('photo') },
    { id: 'text', x: 250, y: 22, w: 194, title: 'Read all text', sub: 'find writing, recognise characters', body: thumb('text') },
    { id: 'masks', x: 250, y: 262, w: 194, title: 'Outline each unit', sub: 'pixel mask per unit', body: thumb('masks') },
    { id: 'corners', x: 250, y: 502, w: 194, title: 'Find the corners', sub: '8 box corners, in pixels', body: thumb('corners') },
    { id: 'assoc', x: 552, y: 262, w: 194, title: 'Match text to units', sub: 'the mask decides who owns a text', body: thumb('associate') },
    { id: 'identify', x: 846, y: 22, w: 222, title: 'Read & check the ID', sub: 'ISO 6346 check digit + repair', body: identifyBody(f), cls: 'textual' },
    { id: 'lift', x: 846, y: 330, w: 222, title: 'Place it in 3D', sub: 'real size + camera ⇒ position', body: liftBody(f), cls: 'textual' },
    { id: 'camera', x: 846, y: 610, w: 222, kind: 'input', title: 'Camera', sub: 'lens + position (drone metadata)', body: '', cls: 'mini' },
    { id: 'output', x: 1112, y: 222, w: 168, kind: 'output', title: 'Inventory entry', sub: 'what · which · where', body: outputBody(f), cls: 'textual' },
  ];
}

const EDGES = [
  { from: 'photo', to: 'text' },
  { from: 'photo', to: 'masks' },
  { from: 'photo', to: 'corners' },
  { from: 'text', to: 'assoc', label: 'texts + positions' },
  { from: 'masks', to: 'assoc', label: 'unit outlines' },
  { from: 'corners', to: 'assoc', label: 'corner boxes' },
  { from: 'assoc', to: 'identify', label: 'this unit’s texts' },
  { from: 'identify', to: 'lift', label: 'length from type code', ports: ['bottom', 'top'], key: true },
  { from: 'corners', to: 'lift', label: 'corners in pixels' },
  { from: 'camera', to: 'lift', ports: ['top', 'bottom'] },
  { from: 'identify', to: 'output', label: 'ID' },
  { from: 'lift', to: 'output', label: '3D box' },
];

const ORDER = ['photo', 'text', 'masks', 'corners', 'assoc', 'identify', 'camera', 'lift', 'output'];

function details(f) {
  const fix = f.candidates?.[0]?.edits?.match(/(\S+) char (\S)->(\S)/);
  const read = f.ocr.find(o => o.text.length === 11 && o.text !== f.iso)?.text;
  return {
    photo: {
      title: 'The input image',
      plain: 'One ordinary photo. Here: a rendered 3840 × 2160 image of container stacks, seen from 3.5 m height. Nothing about the containers is known in advance: not how many there are, nor where or which ones.',
      tech: '<code>load_image</code> checks the image and camera parameters and writes <code>ImageRef</code>.',
    },
    text: {
      title: 'Read all text',
      plain: 'A text detector finds every patch of writing, and a text recognizer turns each patch into characters, with a probability for every character.',
      why: 'A container carries a lot of text: the ID, the size/type code, logos, weight tables. At this point nobody knows which text is the ID, or which container it belongs to.',
      tech: 'DBNet++ detection + RobustScanner recognition (MMOCR), fine-tuned on synthetic crops. Writes <code>TextSpots</code>: quad, text, per-character probabilities.',
    },
    masks: {
      title: 'Outline each unit',
      plain: 'An instance-segmentation network colours in every unit separately, pixel by pixel, even where stacked containers touch.',
      why: 'The masks are the glue of the pipeline: they decide which text belongs to which box.',
      tech: 'YOLOv8-seg trained on TRUDI (container, tank container, trailer). Writes <code>Instances</code>.',
    },
    corners: {
      title: 'Find the corners',
      plain: 'A keypoint network marks the 8 corners of each box in the image and flags the ones it can’t see. This is the geometry the 3D step uses later.',
      tech: 'YOLOv8-pose with 8 keypoints, trained on synthetic scenes. Writes 2D <code>PoseBoxes</code>. No 3D yet.',
    },
    assoc: {
      title: 'Match text to units',
      plain: 'Each text goes to the unit whose mask contains it. The ID and the type code (yellow) fall inside the highlighted container. The grey texts belong to its neighbours.',
      why: 'The corner outlines of stacked units overlap, but their masks don’t, so even text near an edge lands on the right box.',
      tech: 'Masks are matched 1:1 to pose boxes by IoU (corner hull or detection box vs. mask). Each text spot goes to at most one box. Writes <code>Associations</code>.',
    },
    identify: {
      title: 'Read and check the ID',
      plain: read && fix
        ? `ISO 6346 IDs end in a check digit computed from the other ten characters. The reading “${read}” fails that check. Of all one-character fixes that pass, ${fix[2]} → ${fix[3]} is the most likely (${fix[2]} and ${fix[3]} look alike), and it gives the true ID ${fmtIso(f.iso)}.`
        : `ISO 6346 IDs end in a check digit computed from the other ten characters. The reading passes that check: ${fmtIso(f.iso)}.`,
      why: `The check digit turns “probably right” into “verified” and catches most single-character misreads. The second code, <code>${f.size_type?.code ?? '42G1'}</code>, is the size/type code: its first digit, 4, means 40 ft long.`,
      tech: '<code>ilu-identification</code> ranks candidate repairs by per-character likelihood ratios and decodes the size/type code. Writes <code>IdentifiedILUs</code>.',
    },
    camera: {
      title: 'Camera calibration',
      plain: 'Focal length, plus where the camera stands and where it looks. On a drone this comes from its metadata: lens, GPS position and attitude.',
      tech: 'Intrinsics (fx, fy, cx, cy) and extrinsics (position, Euler angles) in the pipeline config.',
    },
    lift: {
      title: 'Place it in 3D',
      plain: `With the camera known and the box’s real size known (${(f.size_type?.length_m ?? 12.19).toFixed(2)} m × 2.44 m × ${(f.size_type?.height_m ?? 2.59).toFixed(2)} m), there is only one way to put the box in the world so its corners land where they were found in the image. This one lands ${f.center_error_m.toFixed(2)} m from its true position.`,
      why: 'Without the type code the length has to be guessed. From the front a 40 ft and a 20 ft container look the same, so the guess ends up about 3 m off. Try <em>size guessed</em> in the demo above.',
      tech: 'Perspective-n-Point fit in <code>ilu-pose-estimation</code>, constrained to upright boxes standing on the ground or on another tier. Works from 2 visible corners. Writes 3D <code>PoseBoxes</code>.',
    },
    output: {
      title: 'One inventory entry',
      plain: 'For every unit: what it is, which one it is, where it is, and how sure the system is. A unit without a verified ID stays “unknown” rather than getting a guess.',
      tech: '<code>fuse</code> merges pose, identification and confidences into <code>ILURecords</code> (JSON).',
    },
  };
}

export function initFlow(data, els) {
  const { flow, svg, detail, playBtn, stepEl } = els;
  const f = data.focus;
  const ns = nodes(f);
  const text = details(f);
  const byId = {};

  for (const n of ns) {
    const el = document.createElement('button');
    el.type = 'button';
    el.className = `fnode ${n.kind || ''} ${n.cls || ''}`;
    el.style.left = `${n.x}px`; el.style.top = `${n.y}px`; el.style.width = `${n.w}px`;
    el.innerHTML = `${n.body ? `<div class="fbody">${n.body}</div>` : ''}<div class="ftext"><b>${n.title}</b><span>${n.sub}</span></div>`;
    el.addEventListener('click', () => { stop(); select(n.id); });
    el.addEventListener('pointerenter', () => trace(n.id));
    el.addEventListener('pointerleave', () => trace(current));
    flow.appendChild(el);
    byId[n.id] = { ...n, el };
  }

  // group frame: everything from association on runs once per unit
  const frame = document.createElement('div');
  frame.className = 'fgroup';
  Object.assign(frame.style, { left: '524px', top: '6px', width: '572px', height: '584px' });
  frame.innerHTML = '<span>for each unit</span>';
  flow.prepend(frame);

  const NSS = 'http://www.w3.org/2000/svg';
  const defs = document.createElementNS(NSS, 'defs');
  defs.innerHTML = `
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#4b5a6b"/></marker>
    <marker id="arr-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#22d3ee"/></marker>
    <marker id="arr-key" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#fde047"/></marker>`;
  svg.appendChild(defs);

  const port = (n, side) => {
    const r = n.el.getBoundingClientRect(), fr = flow.getBoundingClientRect();
    const s = fr.width / W;
    const x = (r.left - fr.left) / s, y = (r.top - fr.top) / s, w = r.width / s, h = r.height / s;
    return { right: [x + w, y + h / 2], left: [x, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h] }[side];
  };

  const edges = EDGES.map(e => {
    const path = document.createElementNS(NSS, 'path');
    path.setAttribute('class', `fedge${e.key ? ' key' : ''}`);
    svg.appendChild(path);
    let chip = null;
    if (e.label) {
      chip = document.createElement('span');
      chip.className = `fchip${e.key ? ' key' : ''}`;
      chip.textContent = e.label;
      flow.appendChild(chip);
    }
    return { ...e, path, chip };
  });

  function layoutEdges() {
    for (const e of edges) {
      const [ps, pt] = e.ports || ['right', 'left'];
      const [x1, y1] = port(byId[e.from], ps);
      const [x2, y2] = port(byId[e.to], pt);
      let d;
      if (ps === 'right') {
        const dx = Math.max(40, (x2 - x1) / 2);
        d = `M${x1},${y1} C${x1 + dx},${y1} ${x2 - dx},${y2} ${x2 - 2},${y2}`;
      } else {
        const dy = (y2 - y1) / 2;
        d = `M${x1},${y1} C${x1},${y1 + dy} ${x2},${y2 - dy} ${x2},${y2 + (y2 > y1 ? -2 : 2)}`;
      }
      e.path.setAttribute('d', d);
      if (e.chip) {
        const len = e.path.getTotalLength();
        const p = e.path.getPointAtLength(len * (e.from === 'corners' && e.to === 'lift' ? .62 : .5));
        e.chip.style.left = `${p.x}px`; e.chip.style.top = `${p.y}px`;
      }
    }
    trace(current);
  }

  // ---------- scaling ----------
  const shell = flow.parentElement;
  function scale() {
    const s = Math.max(.6, Math.min(1, shell.clientWidth / W));
    flow.style.transform = `scale(${s})`;
    shell.style.height = `${H * s}px`;
  }
  new ResizeObserver(() => { scale(); layoutEdges(); }).observe(shell);
  scale();

  // ---------- selection / tracing ----------
  let current = null;
  function upstream(id, acc = new Set()) {
    acc.add(id);
    for (const e of EDGES) if (e.to === id && !acc.has(e.from)) upstream(e.from, acc);
    return acc;
  }
  function trace(id) {
    const set = id ? upstream(id) : null;
    for (const n of Object.values(byId)) {
      n.el.classList.toggle('on', n.id === id);
      n.el.classList.toggle('dim', !!set && !set.has(n.id));
    }
    for (const e of edges) {
      const on = !!set && set.has(e.from) && set.has(e.to);
      e.path.classList.toggle('on', on);
      e.path.classList.toggle('dim', !!set && !on);
      e.path.setAttribute('marker-end', `url(#${e.key && (on || !set) ? 'arr-key' : on ? 'arr-on' : 'arr'})`);
      if (e.chip) { e.chip.classList.toggle('on', on); e.chip.classList.toggle('dim', !!set && !on); }
    }
  }
  function select(id) {
    current = id;
    trace(id);
    const t = text[id];
    const idx = ORDER.indexOf(id);
    stepEl.textContent = idx >= 0 ? idx + 1 : '–';
    detail.innerHTML = t ? `
      <div class="fd-main">
        <h3>${t.title}</h3>
        <p>${t.plain}</p>
        ${t.why ? `<p class="why">${t.why}</p>` : ''}
      </div>
      <div class="fd-tech"><h4>under the hood</h4><p>${t.tech}</p></div>` : '';
    detail.classList.add('show');
  }

  // ---------- play ----------
  let timer = null;
  function stop() { clearInterval(timer); timer = null; playBtn.textContent = '▶ play'; }
  function play() {
    let i = Math.max(0, ORDER.indexOf(current) + 1);
    if (i >= ORDER.length) i = 0;
    select(ORDER[i]);
    playBtn.textContent = '❚❚ pause';
    timer = setInterval(() => {
      i += 1;
      if (i >= ORDER.length) { stop(); return; }
      select(ORDER[i]);
    }, 4200);
  }
  playBtn.addEventListener('click', () => (timer ? stop() : play()));
  document.getElementById('flow-total').textContent = ORDER.length;

  layoutEdges();
  window.addEventListener('load', layoutEdges);
  detail.innerHTML = `<div class="fd-main"><h3>Follow one container</h3>
    <p>Each box is one step. Click a step to see what it does, why it’s needed and what runs under the hood, or press <b>play</b> to walk through all of them in order.</p></div>
    <div class="fd-tech"><h4>the example</h4><p>Container <code>${fmtIso(f.iso)}</code> from the demo above: a 40&nbsp;ft box in the upper tier whose ID was misread once and repaired.</p></div>`;
}
