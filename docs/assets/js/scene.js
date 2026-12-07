// Interactive 3D reconstruction + linked input image for the demo section.
// Data: docs/data/showcase.json, written by tools/build_showcase.py.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const EDGES = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
const FACES = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[3,2,6,7],[0,3,7,4],[1,2,6,5]];
const STATUS_COLOR = { ok: '#4ade80', bad: '#f87171', none: '#8b97a8' };
const BG = 0x0d1218;

// world: x, y on the ground, z up  ->  three.js: y up
const toV = ([x, y, z]) => new THREE.Vector3(x, z, -y);
const fmtIso = (c) => c && c.length === 11 ? `${c.slice(0,4)} ${c.slice(4,10)} ${c.slice(10)}` : (c || '');
const ease = (t) => t < .5 ? 4*t*t*t : 1 - Math.pow(-2*t + 2, 3) / 2;

// ok / bad: ID checked against ground truth. unchecked: an ID was read, but the
// box matched no true container, so there is nothing to compare it with.
export function statusOf(rec) {
  if (!rec.iso) return 'none';
  if (!rec.eval) return 'unchecked';
  return rec.eval.id_correct === false ? 'bad' : 'ok';
}

function boxGeometry(corners) {
  const pos = new Float32Array(FACES.length * 6 * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  writeBox(geo, corners);
  return geo;
}

function writeBox(geo, corners) {
  const p = geo.attributes.position.array;
  let k = 0;
  for (const [a, b, c, d] of FACES) {
    for (const i of [a, b, c, a, c, d]) { p[k++] = corners[i].x; p[k++] = corners[i].y; p[k++] = corners[i].z; }
  }
  geo.attributes.position.needsUpdate = true;
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
}

function edgeGeometry(corners) {
  const pos = new Float32Array(EDGES.length * 2 * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  writeEdges(geo, corners);
  return geo;
}

function writeEdges(geo, corners) {
  const p = geo.attributes.position.array;
  let k = 0;
  for (const [a, b] of EDGES) for (const i of [a, b]) { p[k++] = corners[i].x; p[k++] = corners[i].y; p[k++] = corners[i].z; }
  geo.attributes.position.needsUpdate = true;
  geo.computeBoundingSphere();
}

const topCenter = (corners) => {
  const sorted = [...corners].sort((a, b) => b.y - a.y).slice(0, 4);
  return sorted.reduce((s, v) => s.add(v), new THREE.Vector3()).multiplyScalar(.25);
};

export function initScene(data, els) {
  const { mount, labelsEl, info, pipImg, pipSvg, stats, note } = els;
  const guessById = Object.fromEntries((data.guess?.records || []).map(r => [r.id, r]));

  // ---------- renderer ----------
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  mount.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(BG);
  scene.fog = new THREE.Fog(BG, 70, 160);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 500);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.495;

  scene.add(new THREE.HemisphereLight(0xdfe9f5, 0x1a1f26, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(-30, 60, 25);
  scene.add(sun);

  // ---------- boxes ----------
  const units = [];
  const all = new THREE.Box3();
  for (const rec of data.records) {
    if (!rec.world) continue;
    const code = rec.world.map(toV);
    const g = guessById[rec.id]?.world?.map(toV) || code;
    const cur = code.map(v => v.clone());
    const mat = new THREE.MeshStandardMaterial({
      color: rec.color, roughness: .75, metalness: .05, transparent: true, opacity: .9,
      side: THREE.DoubleSide, emissive: 0x000000,
    });
    const mesh = new THREE.Mesh(boxGeometry(cur), mat);
    mesh.userData.id = rec.id;
    const edgeMat = new THREE.LineBasicMaterial({ color: new THREE.Color(rec.color).lerp(new THREE.Color(0xffffff), .45) });
    const edges = new THREE.LineSegments(edgeGeometry(cur), edgeMat);
    scene.add(mesh, edges);
    code.forEach(v => all.expandByPoint(v));
    const label = document.createElement('div');
    label.className = `tag ${statusOf(rec)}`;
    label.textContent = rec.iso ? fmtIso(rec.iso) : 'no ID';
    labelsEl.appendChild(label);
    units.push({ rec, mesh, edges, mat, edgeMat, code, guess: g, cur, label, baseEdge: edgeMat.color.clone() });
  }
  const byId = Object.fromEntries(units.map(u => [u.rec.id, u]));

  // ground truth wireframes
  const gtGroup = new THREE.Group();
  const gtMat = new THREE.LineDashedMaterial({ color: 0xffffff, dashSize: .35, gapSize: .22, transparent: true, opacity: .85 });
  for (const b of data.gt) {
    const line = new THREE.LineSegments(edgeGeometry(b.world.map(toV)), gtMat);
    line.computeLineDistances();
    gtGroup.add(line);
  }
  gtGroup.visible = false;
  scene.add(gtGroup);

  // Frame on the placed units, robustly: median centre, and a radius that
  // covers most of them, so one far-off stack doesn't leave the view empty.
  const centres = units.filter(u => u.rec.eval).map(u => u.code.reduce((s, v) => s.add(v), new THREE.Vector3()).multiplyScalar(1 / 8));
  if (!centres.length) units.forEach(u => centres.push(u.code[0].clone()));
  const med = (a) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
  const center = new THREE.Vector3(med(centres.map(c => c.x)), med(centres.map(c => c.y)), med(centres.map(c => c.z)));
  const dists = centres.map(c => c.distanceTo(center)).sort((a, b) => a - b);
  const radius = Math.max(8, dists[Math.floor(dists.length * .75)] + 7);
  const size = all.getSize(new THREE.Vector3());

  // camera + frustum
  let camPos = null;
  if (data.camera) {
    camPos = toV(data.camera.position);
    const f = data.camera.frustum.map(toV);
    const pts = [];
    for (let i = 0; i < 4; i++) pts.push(camPos, f[i], f[i], f[(i + 1) % 4]);
    const frus = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0x22d3ee, transparent: true, opacity: .8 }));
    const dot = new THREE.Mesh(new THREE.SphereGeometry(.35, 16, 12), new THREE.MeshBasicMaterial({ color: 0x22d3ee }));
    dot.position.copy(camPos);
    scene.add(frus, dot);
    all.expandByPoint(camPos);
  }

  // ground
  const span = Math.max(size.x, size.z, 20) * 3;
  const grid = new THREE.GridHelper(span, Math.round(span / 2), 0x2a3542, 0x18202a);
  grid.position.set(center.x, 0, center.z);
  const ground = new THREE.Mesh(new THREE.CircleGeometry(span / 2, 64),
    new THREE.MeshBasicMaterial({ color: 0x0f161e }));
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(center.x, -0.01, center.z);
  scene.add(ground, grid);

  const camLabel = document.createElement('div');
  camLabel.className = 'tag cam';
  camLabel.textContent = 'camera';
  if (camPos) labelsEl.appendChild(camLabel);

  // ---------- views ----------
  function photoView() {
    const c = data.camera;
    const r = c.r_cw;
    const dir = toV([r[0][2], r[1][2], r[2][2]]).normalize();
    const up = toV([-r[0][1], -r[1][1], -r[2][1]]).normalize();
    const t = center.clone().sub(camPos).dot(dir);
    const fov = 2 * Math.atan(c.image_size[1] / 2 / c.fy) * 180 / Math.PI;
    return { pos: camPos.clone(), target: camPos.clone().addScaledVector(dir, t), fov, up };
  }
  function obliqueView() {
    const p = photoView();
    const back = p.pos.clone().sub(center).setY(0).normalize();
    const side = new THREE.Vector3(0, 1, 0).cross(back).normalize();
    const dist = radius * 2.3 * Math.max(1, Math.pow(1.6 / camera.aspect, .75));
    const pos = center.clone().addScaledVector(back, dist * .78).addScaledVector(side, dist * .5).setY(center.y + dist * .5);
    return { pos, target: center.clone(), fov: 40, up: new THREE.Vector3(0, 1, 0) };
  }
  function topView() {
    return { pos: center.clone().add(new THREE.Vector3(0.01, radius * 2.6, 0.01)), target: center.clone(), fov: 40, up: new THREE.Vector3(0, 1, 0) };
  }
  function applyView(v) {
    camera.position.copy(v.pos); camera.up.copy(v.up); camera.fov = v.fov;
    controls.target.copy(v.target); camera.updateProjectionMatrix(); camera.lookAt(v.target);
  }

  let flight = null;
  function flyTo(view, ms = 1800) {
    const from = { pos: camera.position.clone(), target: controls.target.clone(), fov: camera.fov, up: camera.up.clone() };
    flight = { from, to: view, t0: performance.now(), ms };
    controls.enabled = false;
    controls.autoRotate = false;
  }

  // ---------- size mode ----------
  let mode = 'code';
  let morph = null;
  function setMode(m) {
    if (m === mode || !data.guess) return;
    mode = m;
    morph = { t0: performance.now(), ms: 900, from: units.map(u => u.cur.map(v => v.clone())) };
    renderStats();
    refreshInfo();
  }

  // ---------- 2D overlay ----------
  pipImg.src = data.image.src;
  pipSvg.setAttribute('viewBox', `0 0 ${data.image.width} ${data.image.height}`);
  const NS = 'http://www.w3.org/2000/svg';
  const polys = {};
  for (const rec of data.records) {
    if (!rec.outline_px.length) continue;
    const p = document.createElementNS(NS, 'polygon');
    p.setAttribute('points', rec.outline_px.map(q => q.join(',')).join(' '));
    p.setAttribute('class', `o ${statusOf(rec)}`);
    p.addEventListener('pointerenter', () => setHover(rec.id));
    p.addEventListener('pointerleave', () => setHover(null));
    p.addEventListener('click', (e) => { e.stopPropagation(); setPinned(rec.id); });
    pipSvg.appendChild(p);
    polys[rec.id] = p;
  }

  // ---------- hover / pin ----------
  let hover = null, pinned = null, showAll = false;
  const active = () => hover || pinned;
  function setHover(id) { hover = id; refreshHighlight(); }
  function setPinned(id) { pinned = pinned === id ? null : id; refreshHighlight(); }
  function refreshHighlight() {
    const id = active();
    for (const u of units) {
      const on = u.rec.id === id;
      u.mat.emissive.set(on ? 0x2a3b44 : 0x000000);
      u.mat.opacity = id && !on ? .35 : .9;
      u.edgeMat.color.copy(on ? new THREE.Color(0xffffff) : u.baseEdge);
      u.label.classList.toggle('on', on);
      u.label.classList.toggle('dim', !!id && !on && showAll);
    }
    for (const [pid, p] of Object.entries(polys)) p.classList.toggle('on', pid === id);
    pipSvg.classList.toggle('focus', !!id);
    refreshInfo();
  }

  // Info card: the three questions of the page, answered for one unit.
  function row(key, value, mark, sub = '') {
    const icon = { ok: '✓', bad: '✗', none: '–' }[mark] || '';
    return `<div class="ir"><span class="ik">${key}</span><div class="iv">${value}${sub ? `<div class="is">${sub}</div>` : ''}</div><span class="im ${mark || ''}">${icon}</span></div>`;
  }
  function errBar(m, placed) {
    const pct = Math.min(1, m / 4) * 100;
    const cls = !placed ? 'bad' : m < 0.5 ? 'ok' : 'mid';
    return `<div class="ebar"><i class="${cls}" style="width:${Math.max(pct, 2)}%"></i><b style="left:50%"></b></div>`;
  }
  function refreshInfo() {
    const id = active();
    const u = id && byId[id];
    if (!u) {
      info.innerHTML = '<div class="info-empty">Point at a container in the 3D view or in the input image</div>';
      info.classList.remove('show');
      return;
    }
    const r = u.rec, st = statusOf(r), g = guessById[r.id];
    const kind = r.category === 'container' ? 'Container' : r.category[0].toUpperCase() + r.category.slice(1);

    // what
    let what;
    if (mode === 'code' || !g) {
      what = r.size_source === 'type_code'
        ? row('what', `${r.size} ft ${r.category}`, r.eval?.size_correct === false ? 'bad' : 'ok', `length read from the size code <code>${r.type_code}</code>`)
        : row('what', `${r.size || '?'} ft ${r.category}`, r.eval?.size_correct ? 'ok' : r.eval ? 'bad' : 'none', 'no size code read, length guessed from the image');
    } else {
      const wrong = r.size && g.size !== r.size;
      what = row('what', `${g.size} ft ${r.category}`, wrong ? 'bad' : 'ok', wrong ? `guessed from the image; really ${r.size} ft` : 'guessed from the image');
    }

    // which
    let which;
    const read = r.id_repair ? r.ocr.find(o => o.text.length === 11 && o.text !== r.iso)?.text : null;
    const repair = r.id_repair ? r.id_repair.edits.replace(/(\S)->(\S)/, '$1 → $2') : '';
    if (st === 'ok') {
      which = row('which', `<code class="big">${fmtIso(r.iso)}</code>`, 'ok',
        read ? `read as “${read}”, fixed by the check digit (${repair})` : 'read directly, check digit valid');
    } else if (st === 'bad') {
      which = row('which', `<code class="big strike">${fmtIso(r.iso)}</code>`, 'bad',
        `${read ? `read as “${read}”, “fixed” (${repair}) to a valid but wrong code. ` : 'valid check digit, but not this unit. '}Truly <code>${fmtIso(r.eval.gt_iso)}</code>`);
    } else if (st === 'unchecked') {
      which = row('which', `<code class="big">${fmtIso(r.iso)}</code>`, 'none',
        'read, but can’t be checked: this box is not near any true container');
    } else {
      which = row('which', '<span class="muted">unknown</span>', 'none',
        `no valid ID among the texts read${r.eval?.gt_iso ? `. Truly <code>${fmtIso(r.eval.gt_iso)}</code>` : ''}`);
    }

    // where
    let where;
    const err = mode === 'code' || !g ? r.eval?.center_error_m : g.off_m;
    const placed = mode === 'code' || !g ? !!r.eval : g.matched;
    if (err == null) {
      where = row('where', '<span class="warn">no true container nearby</span>', 'bad', 'more than 2 m from any real unit');
    } else {
      const txt = err < 1 ? `${Math.round(err * 100)} cm` : `${err.toFixed(1)} m`;
      where = row('where', `${txt} from its true position`, placed ? 'ok' : 'bad',
        `${errBar(err, placed)}${placed ? '' : 'more than 2 m off: counted as not placed'}`);
    }

    const texts = r.ocr.length
      ? `<div class="itexts">${r.ocr.map(o => `<span>${o.text}</span>`).join('')}</div>` : '';
    info.innerHTML = `
      <div class="info-head"><i class="dot" style="background:${r.color}"></i><b>${kind}</b>
        <span class="hint">${pinned === r.id ? 'pinned · click again to release' : 'click to pin'}</span></div>
      ${what}${which}${where}
      ${texts ? `<div class="ir"><span class="ik">text</span><div class="iv">${texts}</div><span></span></div>` : ''}`;
    info.classList.add('show');
  }

  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  let downAt = null;
  function pick(ev) {
    const rect = renderer.domElement.getBoundingClientRect();
    ndc.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    const hit = raycaster.intersectObjects(units.map(u => u.mesh))[0];
    return hit ? hit.object.userData.id : null;
  }
  renderer.domElement.addEventListener('pointermove', (ev) => {
    if (ev.buttons) return;
    const id = pick(ev);
    if (id !== hover) setHover(id);
    renderer.domElement.style.cursor = id ? 'pointer' : 'grab';
  });
  renderer.domElement.addEventListener('pointerleave', () => setHover(null));
  renderer.domElement.addEventListener('pointerdown', (ev) => { downAt = [ev.clientX, ev.clientY]; });
  renderer.domElement.addEventListener('pointerup', (ev) => {
    if (!downAt || Math.hypot(ev.clientX - downAt[0], ev.clientY - downAt[1]) > 4) return;
    const id = pick(ev);
    if (id) setPinned(id); else { pinned = null; refreshHighlight(); }
  });
  controls.addEventListener('start', () => { controls.autoRotate = false; });

  // ---------- stats ----------
  function renderStats() {
    const m = mode === 'code' ? data.metrics : data.guess.metrics;
    const recs = data.records;
    const ok = recs.filter(r => statusOf(r) === 'ok').length;
    const bad = recs.filter(r => statusOf(r) === 'bad').length;
    const none = recs.length - ok - bad;
    stats.innerHTML = `
      <div><b>${m.n_gt}</b><span>containers in view</span></div>
      <div class="${mode === 'guess' ? 'hot-bad' : ''}"><b>${m.n_matched}</b><span>placed within 2 m</span></div>
      <div><b>${(m.median_center_error_m * 100).toFixed(0)} cm</b><span>median error of placed</span></div>
      <div><b>${ok}</b><span>IDs read correctly</span></div>
      <div><b>${bad}</b><span>IDs read wrong</span></div>
      <div><b>${none}</b><span>no ID, or not checkable</span></div>`;
    note.classList.toggle('guess', mode === 'guess');
  }
  renderStats();

  // ---------- layout + loop ----------
  function resize() {
    const w = mount.clientWidth, h = mount.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(mount);
  resize();

  const tmp = new THREE.Vector3();
  function placeLabel(el, world) {
    tmp.copy(world).project(camera);
    if (tmp.z > 1 || tmp.z < -1) { el.style.display = 'none'; return; }
    el.style.display = '';
    el.style.transform = `translate(-50%, -100%) translate(${(tmp.x + 1) / 2 * mount.clientWidth}px, ${(1 - tmp.y) / 2 * mount.clientHeight}px)`;
  }

  function frame(now) {
    if (flight) {
      const t = Math.min(1, (now - flight.t0) / flight.ms), k = ease(t);
      camera.position.lerpVectors(flight.from.pos, flight.to.pos, k);
      controls.target.lerpVectors(flight.from.target, flight.to.target, k);
      camera.up.lerpVectors(flight.from.up, flight.to.up, k).normalize();
      camera.fov = flight.from.fov + (flight.to.fov - flight.from.fov) * k;
      camera.updateProjectionMatrix();
      camera.lookAt(controls.target);
      if (t >= 1) { flight = null; controls.enabled = true; camera.up.set(0, 1, 0); }
    }
    if (morph) {
      const t = Math.min(1, (now - morph.t0) / morph.ms), k = ease(t);
      units.forEach((u, i) => {
        const target = mode === 'code' ? u.code : u.guess;
        u.cur.forEach((v, j) => v.lerpVectors(morph.from[i][j], target[j], k));
        writeBox(u.mesh.geometry, u.cur);
        writeEdges(u.edges.geometry, u.cur);
      });
      if (t >= 1) morph = null;
    }
    if (!flight) controls.update();
    for (const u of units) placeLabel(u.label, topCenter(u.cur).add(new THREE.Vector3(0, .35, 0)));
    if (camPos) placeLabel(camLabel, camPos.clone().add(new THREE.Vector3(0, .8, 0)));
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }

  if (camPos) applyView(photoView()); else applyView(obliqueView());
  requestAnimationFrame(frame);

  // intro: start where the photo was taken, then fly out once visible
  let introDone = false;
  new IntersectionObserver((entries, obs) => {
    if (introDone || !entries.some(e => e.isIntersecting)) return;
    introDone = true;
    obs.disconnect();
    setTimeout(() => {
      flyTo(obliqueView(), 2600);
      setTimeout(() => { if (controls.enabled) controls.autoRotate = true; controls.autoRotateSpeed = .5; }, 2700);
    }, 900);
  }, { threshold: .45 }).observe(mount);

  return {
    setMode,
    showGT: (on) => { gtGroup.visible = on; },
    showIds: (on) => { showAll = on; labelsEl.classList.toggle('all', on); refreshHighlight(); },
    camView: () => camPos && flyTo(photoView()),
    topView: () => flyTo(topView()),
    obliqueView: () => flyTo(obliqueView()),
  };
}
