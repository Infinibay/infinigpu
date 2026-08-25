// Focused browser-wire regression for canonical cursor plane metadata.
// Run with: node client/infinipixel-cursor.test.mjs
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
  'canonicalCursorMetadata',
  'handlePlane',
].map(functionSource).join('\n');

const PLANE_HDR = 36;
const PLANE_VERSION = 1;
const P_OP = { DEFINE: 1, MOVE: 2, DATA: 3, DESTROY: 4, WEBGL_COMPOSITE: 5 };
const P_KIND_CURSOR = 1, P_KIND_VIDEO = 2;
const P_CURSOR_MAX_DIMENSION = 256;
const P_CURSOR_MAX_PAYLOAD_BYTES = P_CURSOR_MAX_DIMENSION * P_CURSOR_MAX_DIMENSION * 4;
const P_FLAG = { VISIBLE: 1, PREMULTIPLIED: 2, WARP: 4, RELATIVE: 8 };
const P_FLAG_KNOWN = P_FLAG.VISIBLE | P_FLAG.PREMULTIPLIED | P_FLAG.WARP | P_FLAG.RELATIVE;

let spriteBuilds = 0, draws = 0;
function buildSprite(_body, _off, w, h) {
  spriteBuilds++;
  return { w, h };
}
function drawCursor() { draws++; }
function syncCursorCanvasSize() { return false; }
function canonicalCompositeGeometry() { throw new Error('composite branch unexpectedly reached'); }
const compositeCanvas = { width: 1, height: 1 };
const ccomctx = {};

const cursorHarness = Function(
  'PLANE_HDR', 'PLANE_VERSION', 'P_OP', 'P_KIND_CURSOR', 'P_KIND_VIDEO',
  'P_CURSOR_MAX_DIMENSION', 'P_CURSOR_MAX_PAYLOAD_BYTES', 'P_FLAG', 'P_FLAG_KNOWN',
  'buildSprite', 'drawCursor',
  'syncCursorCanvasSize',
  'canonicalCompositeGeometry', 'compositeCanvas', 'ccomctx',
  `let cur = null; ${browserFunctions};
   return { handlePlane, current: () => cur };`,
)(
  PLANE_HDR, PLANE_VERSION, P_OP, P_KIND_CURSOR, P_KIND_VIDEO,
  P_CURSOR_MAX_DIMENSION, P_CURSOR_MAX_PAYLOAD_BYTES, P_FLAG, P_FLAG_KNOWN,
  buildSprite, drawCursor,
  syncCursorCanvasSize,
  canonicalCompositeGeometry, compositeCanvas, ccomctx,
);

function message({
  op = P_OP.DEFINE,
  kind = P_KIND_CURSOR,
  flags = P_FLAG.VISIBLE,
  planeId = 0,
  format = op === P_OP.DEFINE ? 1 : 0,
  zOrder = 0,
  width = op === P_OP.DEFINE ? 2 : 0,
  height = op === P_OP.DEFINE ? 2 : 0,
  hotX = op === P_OP.DEFINE ? 1 : 0,
  hotY = op === P_OP.DEFINE ? 1 : 0,
  posX = op === P_OP.DESTROY ? 0 : 11,
  posY = op === P_OP.DESTROY ? 0 : -7,
  body = op === P_OP.DEFINE ? new Uint8Array(16) : new Uint8Array(),
} = {}) {
  const bytes = new Uint8Array(PLANE_HDR + body.length);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x4c504958, true);
  bytes[4] = PLANE_VERSION;
  bytes[5] = op;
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

function dispatch(options) {
  const { bytes, view } = message(options);
  cursorHarness.handlePlane(view, bytes);
}

// Canonical DEFINE accepts all producer-valid shape flags and establishes state.
dispatch({ flags: P_FLAG.VISIBLE | P_FLAG.PREMULTIPLIED | P_FLAG.WARP });
assert.equal(spriteBuilds, 1);
assert.deepEqual(cursorHarness.current(), {
  sprite: { w: 2, h: 2 }, posX: 11, posY: -7, visible: true,
});

// The exact device-supported boundary remains accepted.
dispatch({
  width: P_CURSOR_MAX_DIMENSION,
  height: P_CURSOR_MAX_DIMENSION,
  hotX: P_CURSOR_MAX_DIMENSION - 1,
  hotY: P_CURSOR_MAX_DIMENSION - 1,
  body: new Uint8Array(P_CURSOR_MAX_DIMENSION * P_CURSOR_MAX_DIMENSION * 4),
});
assert.equal(spriteBuilds, 2);
assert.deepEqual(cursorHarness.current().sprite, {
  w: P_CURSOR_MAX_DIMENSION, h: P_CURSOR_MAX_DIMENSION,
});

function assertRejected(options, label) {
  const before = structuredClone(cursorHarness.current());
  const beforeBuilds = spriteBuilds, beforeDraws = draws;
  dispatch(options);
  assert.deepEqual(cursorHarness.current(), before, `${label} changed cursor state`);
  assert.equal(spriteBuilds, beforeBuilds, `${label} built a sprite`);
  assert.equal(draws, beforeDraws, `${label} redrew the cursor`);
}

for (const [options, label] of [
  [{ planeId: 1 }, 'nonzero plane id'],
  [{ zOrder: 1 }, 'nonzero z-order'],
  [{ format: 0 }, 'DEFINE format'],
  [{ width: 0, body: new Uint8Array() }, 'zero DEFINE width'],
  [{ width: P_CURSOR_MAX_DIMENSION + 1, height: 1, hotX: 0, hotY: 0,
     body: new Uint8Array((P_CURSOR_MAX_DIMENSION + 1) * 4) }, 'oversized DEFINE width'],
  [{ width: 1, height: P_CURSOR_MAX_DIMENSION + 1, hotX: 0, hotY: 0,
     body: new Uint8Array((P_CURSOR_MAX_DIMENSION + 1) * 4) }, 'oversized DEFINE height'],
  [{ hotX: 2 }, 'out-of-bounds hotspot'],
  [{ body: new Uint8Array(15) }, 'short DEFINE body'],
  [{ flags: P_FLAG.VISIBLE | P_FLAG.RELATIVE }, 'visible relative DEFINE'],
  [{ op: P_OP.DATA, body: new Uint8Array() }, 'cursor DATA'],
]) assertRejected(options, label);

// MOVE is header-only, carries no dimensions/format, and may carry hotspot metadata.
dispatch({ op: P_OP.MOVE, flags: P_FLAG.VISIBLE | P_FLAG.WARP, hotX: 9, hotY: 8, posX: 24, posY: 30 });
assert.deepEqual(cursorHarness.current(), {
  sprite: { w: P_CURSOR_MAX_DIMENSION, h: P_CURSOR_MAX_DIMENSION },
  posX: 24, posY: 30, visible: true,
});
for (const [options, label] of [
  [{ op: P_OP.MOVE, format: 1 }, 'MOVE format'],
  [{ op: P_OP.MOVE, width: 1 }, 'MOVE dimensions'],
  [{ op: P_OP.MOVE, body: new Uint8Array(1) }, 'MOVE body'],
  [{ op: P_OP.MOVE, flags: P_FLAG.VISIBLE | P_FLAG.RELATIVE }, 'visible relative MOVE'],
]) assertRejected(options, label);

// DESTROY has an entirely zero semantic header apart from kind/op/version.
dispatch({ op: P_OP.DESTROY, flags: 0 });
assert.equal(cursorHarness.current().visible, false);
for (const [options, label] of [
  [{ op: P_OP.DESTROY, flags: P_FLAG.VISIBLE }, 'DESTROY flags'],
  [{ op: P_OP.DESTROY, hotX: 1 }, 'DESTROY hotspot'],
  [{ op: P_OP.DESTROY, posX: 1 }, 'DESTROY position'],
  [{ op: P_OP.DESTROY, body: new Uint8Array(1) }, 'DESTROY body'],
]) assertRejected(options, label);

console.log('canonical cursor browser fixtures: 22/22 passed');
