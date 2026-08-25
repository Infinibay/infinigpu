// Focused browser-wire regression for WEBGL_COMPOSITE metadata validation.
// Run with: node client/infinipixel-composite.test.mjs
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';

const html = readFileSync(new URL('./infinipixel.html', import.meta.url), 'utf8');

function functionSource(name) {
  const start = html.indexOf(`function ${name}(`);
  assert.notEqual(start, -1, `missing browser function ${name}`);
  const brace = html.indexOf('{', start);
  let depth = 0;
  for (let i = brace; i < html.length; i++) {
    if (html[i] === '{') depth++;
    if (html[i] === '}' && --depth === 0) return html.slice(start, i + 1);
  }
  throw new Error(`unclosed browser function ${name}`);
}

const browserFunctions = [
  'exactPlanePayload',
  'copyCompositeRgba',
  'canonicalCompositeGeometry',
  'handlePlane',
].map(functionSource).join('\n');

const PLANE_HDR = 36;
const PLANE_VERSION = 1;
const P_OP = { DEFINE: 1, MOVE: 2, DATA: 3, DESTROY: 4, WEBGL_COMPOSITE: 5 };
const P_KIND_CURSOR = 1;
const P_KIND_VIDEO = 2;
const P_COMPOSITE_FORMAT = 1;
const P_FLAG = { VISIBLE: 1, PREMULTIPLIED: 2, WARP: 4, RELATIVE: 8 };
const P_FLAG_KNOWN = P_FLAG.VISIBLE | P_FLAG.PREMULTIPLIED | P_FLAG.WARP | P_FLAG.RELATIVE;

let cur = null;
function buildSprite() { throw new Error('cursor branch unexpectedly reached'); }
function drawCursor() { throw new Error('cursor branch unexpectedly reached'); }
let createCalls = 0;
let putCalls = 0;
const compositeCanvas = { width: 91, height: 73 };
const ccomctx = {
  createImageData(width, height) {
    createCalls++;
    return { data: new Uint8ClampedArray(width * height * 4) };
  },
  putImageData() { putCalls++; },
};

const handlePlane = Function(
  'PLANE_HDR', 'PLANE_VERSION', 'P_OP', 'P_KIND_CURSOR', 'P_KIND_VIDEO',
  'P_COMPOSITE_FORMAT', 'P_FLAG', 'P_FLAG_KNOWN', 'compositeCanvas', 'ccomctx',
  'buildSprite', 'drawCursor',
  `${browserFunctions}; return handlePlane;`,
)(
  PLANE_HDR, PLANE_VERSION, P_OP, P_KIND_CURSOR, P_KIND_VIDEO,
  P_COMPOSITE_FORMAT, P_FLAG, P_FLAG_KNOWN, compositeCanvas, ccomctx,
  buildSprite, drawCursor,
);

function message({
  width = 2,
  height = 1,
  kind = P_KIND_VIDEO,
  format = P_COMPOSITE_FORMAT,
  flags = 0,
  planeId = 0,
  zOrder = 0,
  hotX = 0,
  hotY = 0,
  posX = 0,
  posY = 0,
  body = new Uint8Array([1, 2, 3, 255, 4, 5, 6, 255]),
} = {}) {
  const bytes = new Uint8Array(PLANE_HDR + body.length);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x4c504958, true);
  bytes[4] = PLANE_VERSION;
  bytes[5] = P_OP.WEBGL_COMPOSITE;
  bytes[6] = kind;
  bytes[7] = flags;
  view.setUint32(8, planeId, true);
  bytes[12] = format;
  bytes[13] = zOrder;
  view.setUint16(16, width, true);
  view.setUint16(18, height, true);
  view.setUint16(20, hotX, true);
  view.setUint16(22, hotY, true);
  view.setInt32(24, posX, true);
  view.setInt32(28, posY, true);
  view.setUint32(32, body.length, true);
  bytes.set(body, PLANE_HDR);
  return { bytes, view };
}

function resetSurface() {
  compositeCanvas.width = 91;
  compositeCanvas.height = 73;
  createCalls = 0;
  putCalls = 0;
}

function dispatch(options) {
  const { bytes, view } = message(options);
  handlePlane(view, bytes);
}

function assertRejected(options, label) {
  resetSurface();
  dispatch(options);
  assert.deepEqual(
    [compositeCanvas.width, compositeCanvas.height, createCalls, putCalls],
    [91, 73, 0, 0],
    `${label} mutated the composite canvas`,
  );
}

for (const options of [
  { flags: 0 },
  { flags: P_FLAG.PREMULTIPLIED },
  // Composite identity and stacking are extensible; cursor alone reserves plane zero.
  { planeId: 0xffffffff, zOrder: 0xff },
]) {
  resetSurface();
  dispatch(options);
  assert.deepEqual([compositeCanvas.width, compositeCanvas.height, createCalls, putCalls], [2, 1, 1, 1]);
}

for (const [options, label] of [
  [{ kind: P_KIND_CURSOR }, 'cursor kind'],
  [{ format: 2 }, 'unknown format'],
  [{ flags: P_FLAG.VISIBLE }, 'VISIBLE flag'],
  [{ flags: P_FLAG.WARP }, 'WARP flag'],
  [{ flags: P_FLAG.RELATIVE }, 'RELATIVE flag'],
  [{ hotX: 1 }, 'cursor hotspot'],
  [{ posY: -1 }, 'cursor position'],
  [{ width: 0 }, 'zero width'],
  [{ width: 4097 }, 'oversized width'],
  [{ body: new Uint8Array(7) }, 'short RGBA body'],
  [{ body: new Uint8Array(9) }, 'long RGBA body'],
]) assertRejected(options, label);

console.log('WEBGL_COMPOSITE browser fixtures: 14/14 passed');
