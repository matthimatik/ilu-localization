import { initScene } from './scene.js';
import { initFlow } from './flow.js';
import { initProblem } from './problem.js';

const $ = (id) => document.getElementById(id);

function shortRecord(rec) {
  // the pipeline's record, with the 8 pixel corners folded to keep it readable
  const r = structuredClone(rec);
  if (r.pose) {
    r.pose.corners_px = `[ 8 corners, ${rec.pose.corners_px.filter(c => c.position_px).length} visible ]`;
    r.pose.center_m = r.pose.center_m?.map(v => +v.toFixed(2));
    r.pose.bbox_px = r.pose.bbox_px?.map(v => Math.round(v));
    r.pose.confidence = +r.pose.confidence.toFixed(3);
  }
  for (const k of Object.keys(r.confidences || {})) r.confidences[k] = +r.confidences[k].toFixed(3);
  delete r.embedding_crop_id;
  return r;
}

function highlightJson(obj) {
  const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
  const json = JSON.stringify(obj, null, 2)
    .replace(/\[\s*([^\[\]{}]*?)\s*\]/g, (m, inner) => `[${inner.split(/,\s*/).join(', ')}]`);
  return esc(json)
    .replace(/"\[\s?8 corners, (\d+) visible\s?\]"/g, '@CORNERS$1@')  // keep the fold out of string colouring
    .replace(/("(?:[^"\\]|\\.)*")(\s*:)/g, '<span class="k">$1</span>$2')
    .replace(/: ("(?:[^"\\]|\\.)*")/g, ': <span class="s">$1</span>')
    .replace(/: (-?\d+\.?\d*|null|true|false)/g, ': <span class="n">$1</span>')
    .replace(/@CORNERS(\d+)@/g, '<span class="muted">[ 8 corners, $1 visible ]</span>');
}

async function main() {
  const data = await (await fetch('data/showcase.json')).json();
  initProblem(data);

  try {
    const api = initScene(data, {
      mount: $('scene3d'), labelsEl: $('labels'), info: $('info'),
      pipImg: $('pip-img'), pipSvg: $('pip-svg'), stats: $('scene-stats'), note: $('mode-note'),
    });
    document.querySelectorAll('.seg button').forEach(b => b.addEventListener('click', () => {
      document.querySelectorAll('.seg button').forEach(x => x.classList.toggle('on', x === b));
      api.setMode(b.dataset.mode);
    }));
    $('ids-toggle').addEventListener('change', (e) => api.showIds(e.target.checked));
    $('gt-toggle').addEventListener('change', (e) => api.showGT(e.target.checked));
    $('view-cam').addEventListener('click', api.camView);
    $('view-top').addEventListener('click', api.topView);
    $('loading').remove();
  } catch (err) {
    console.error(err);
    $('loading').textContent = 'The 3D view needs WebGL, which this browser does not provide.';
  }
  $('pip-toggle').addEventListener('click', () => {
    const big = $('pip').classList.toggle('big');
    const t = $('pip-toggle');
    t.textContent = big ? '⤡' : '⤢';
    t.title = big ? 'Make input image small again' : 'Enlarge input image';
    t.setAttribute('aria-label', t.title);
  });

  initFlow(data, {
    flow: $('flow'), svg: $('flow-edges'), detail: $('flow-detail'),
  });

  $('record-json').innerHTML = highlightJson(shortRecord(data.focus.record));
}

// result bars grow when they scroll into view
new IntersectionObserver((entries, obs) => {
  if (entries.some(e => e.isIntersecting)) { $('bars').classList.add('in'); obs.disconnect(); }
}, { threshold: .4 }).observe($('bars'));

main();
