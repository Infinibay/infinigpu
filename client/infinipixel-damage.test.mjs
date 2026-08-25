// Focused browser-wire regression for WebTransport XIPD damage tiles.
// Run with: node client/infinipixel-damage.test.mjs
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';

const html = readFileSync(new URL('./infinipixel.html', import.meta.url), 'utf8');

function functionSource(name) {
  const functionStart = html.indexOf(`function ${name}(`);
  assert.notEqual(functionStart, -1, `missing browser function ${name}`);
  const asyncStart = html.lastIndexOf('async ', functionStart);
  const start = asyncStart >= 0 && asyncStart + 6 === functionStart ? asyncStart : functionStart;
  const brace = html.indexOf('{', start);
  let depth = 0;
  for (let i = brace; i < html.length; i++) {
    if (html[i] === '{') depth++;
    if (html[i] === '}' && --depth === 0) return html.slice(start, i + 1);
  }
  throw new Error(`unclosed browser function ${name}`);
}

const DAMAGE_RECT_HDR = 16;
const DAMAGE_PIXEL_HDR = 12;
const DAMAGE_MAX_DATAGRAM_BYTES = 1200;
const DAMAGE_PIXEL_MAGIC = 0x44504958;
const DAMAGE_VERSION = 2;
const DAMAGE_FORMAT_BGRA8 = 1;
const sources = ['parseDamageDatagram', 'applyDamageDatagram'].map(functionSource).join('\n');

function harness(decoded = 1, renderedFrameSeq = 7) {
  const calls = [];
  const canvas = { width: 4, height: 3 };
  const ctx = {
    createImageData(width, height) {
      calls.push(['create', width, height]);
      return { data: new Uint8ClampedArray(width * height * 4) };
    },
    putImageData(image, x, y) {
      calls.push(['put', x, y, image.data.slice()]);
    },
  };
  const apply = Function(
    'DAMAGE_RECT_HDR', 'DAMAGE_PIXEL_HDR', 'DAMAGE_MAX_DATAGRAM_BYTES',
    'DAMAGE_PIXEL_MAGIC', 'DAMAGE_VERSION', 'DAMAGE_FORMAT_BGRA8',
    'decoded', 'renderedFrameSeq', 'canvas', 'ctx',
    `${sources}; return applyDamageDatagram;`,
  )(
    DAMAGE_RECT_HDR, DAMAGE_PIXEL_HDR, DAMAGE_MAX_DATAGRAM_BYTES,
    DAMAGE_PIXEL_MAGIC, DAMAGE_VERSION, DAMAGE_FORMAT_BGRA8,
    decoded, renderedFrameSeq, canvas, ctx,
  );
  return { apply, calls, canvas };
}

function tile({
  x = 1,
  y = 1,
  width = 2,
  height = 1,
  magic = DAMAGE_PIXEL_MAGIC,
  version = DAMAGE_VERSION,
  format = DAMAGE_FORMAT_BGRA8,
  reserved = 0,
  baseFrameSeq = 7,
  pixels = new Uint8Array([10, 20, 30, 255, 40, 50, 60, 128]),
  suffix = new Uint8Array(),
} = {}) {
  const bytes = new Uint8Array(DAMAGE_RECT_HDR + DAMAGE_PIXEL_HDR + pixels.length + suffix.length);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, x, true);
  view.setUint32(4, y, true);
  view.setUint32(8, width, true);
  view.setUint32(12, height, true);
  view.setUint32(16, magic, true);
  bytes[20] = version;
  bytes[21] = format;
  view.setUint16(22, reserved, true);
  view.setUint32(24, baseFrameSeq, true);
  bytes.set(pixels, DAMAGE_RECT_HDR + DAMAGE_PIXEL_HDR);
  bytes.set(suffix, DAMAGE_RECT_HDR + DAMAGE_PIXEL_HDR + pixels.length);
  return bytes;
}

{
  const { apply, calls, canvas } = harness();
  assert.equal(apply(tile()), true);
  assert.deepEqual(calls[0], ['create', 2, 1]);
  assert.deepEqual(calls[1].slice(0, 3), ['put', 1, 1]);
  assert.deepEqual(
    [...calls[1][3]],
    [30, 20, 10, 255, 60, 50, 40, 128],
    'tightly packed BGRA8 must become RGBA without changing alpha',
  );
  assert.deepEqual(canvas, { width: 4, height: 3 }, 'damage must not resize the full-frame canvas');
}

const malformed = [
  ['zero width', { width: 0, pixels: new Uint8Array() }],
  ['x outside frame', { x: 4 }],
  ['rectangle crosses right edge', { x: 3 }],
  ['rectangle crosses bottom edge', { y: 3 }],
  ['coordinate addition wrap', { x: 0xffffffff }],
  ['wrong magic', { magic: 0x12345678 }],
  ['unsupported version', { version: 3 }],
  ['unsupported format', { format: 2 }],
  ['reserved bits', { reserved: 1 }],
  ['truncated pixels', { pixels: new Uint8Array(7) }],
  ['trailing byte', { suffix: new Uint8Array([0]) }],
];

for (const [label, options] of malformed) {
  const { apply, calls } = harness();
  assert.equal(apply(tile(options)), false, label);
  assert.deepEqual(calls, [], `${label} mutated the canvas`);
}

{
  const { apply, calls } = harness(0, null);
  assert.equal(apply(tile()), false, 'tile before reliable frame');
  assert.deepEqual(calls, [], 'pre-frame tile mutated the canvas');
}

{
  const { apply, calls } = harness(2, 8);
  assert.equal(apply(tile({ baseFrameSeq: 7 })), false,
    'delayed tile overwrote a newer authoritative frame');
  assert.deepEqual(calls, [], 'stale generation mutated the canvas');
  assert.equal(apply(tile({ baseFrameSeq: 8 })), true,
    'tile matching the rendered frame generation was rejected');
}

{
  const { apply, calls } = harness();
  assert.equal(apply(new Uint8Array(DAMAGE_MAX_DATAGRAM_BYTES + 1)), false, 'oversized datagram');
  assert.deepEqual(calls, [], 'oversized datagram mutated the canvas');
}

{
  const lifecycleSources = [
    'escapeHtml',
    'disconnectMessage',
    'closeDamageTransport',
    'handleWebSocketClose',
  ].map(functionSource).join('\n');
  const lifecycle = Function(
    'dot', 'show', 'port',
    `let damageTransport = null;
     let damageTransportStopped = false;
     ${lifecycleSources}
     return {
       install(transport) { damageTransport = transport; },
       close: handleWebSocketClose,
       stopped() { return damageTransportStopped; },
     };`,
  );

  const dot = { className: 'dot live' };
  const messages = [];
  let closeCalls = 0;
  const session = lifecycle(dot, (message) => messages.push(message), '9001');
  session.install({
    close(options) {
      closeCalls++;
      assert.deepEqual(options, {
        closeCode: 0,
        reason: 'authoritative WebSocket closed',
      });
    },
  });

  session.close();
  session.close();
  assert.equal(closeCalls, 1, 'WebSocket close must close WebTransport exactly once');
  assert.equal(session.stopped(), true, 'a closed WebSocket must prevent a replacement session');
  assert.equal(dot.className, 'dot');
  assert.equal(messages.length, 2, 'repeated close UI behavior remains harmless');
}

{
  const startDamageTransportHarness = Function(
    'window', 'WebTransport', 'wtPort', 'wtFingerprint', 'host', 'wtPath',
    'webTransportEndpoint', 'hexToBytes', 'receiveDamageDatagrams',
    'drainReliableWebTransportStreams', 'console',
    `let damageTransport = null;
     let damageTransportStopped = false;
     ${functionSource('startDamageTransport')}
     return {
       start: startDamageTransport,
       active: () => damageTransport,
     };`,
  );
  const expectedFailure = new Error('QUIC setup failed');
  const warnings = [];
  const transports = [];
  let authoritativeWebSocketCloseCalls = 0;
  const authoritativeWebSocket = { close() { authoritativeWebSocketCloseCalls++; } };
  let rejectFirstReady;
  let constructorCalls = 0;
  const session = startDamageTransportHarness(
    { WebTransport: true },
    class {
      constructor() {
        constructorCalls++;
        this.ready = constructorCalls === 1
          ? new Promise((resolve, reject) => { rejectFirstReady = reject; })
          : Promise.resolve();
        transports.push(this);
      }
    },
    9443, null, 'localhost', '/damage',
    (endpointHost, endpointPort, endpointPath) => `https://${endpointHost}:${endpointPort}${endpointPath}`,
    () => { throw new Error('fingerprint conversion unexpectedly reached'); },
    async () => {},
    async () => {},
    { warn: (...args) => warnings.push(args) },
  );

  const firstStart = session.start();
  await Promise.resolve();
  assert.equal(session.active(), transports[0], 'starting WebTransport was not tracked');
  await session.start();
  assert.equal(constructorCalls, 1, 'overlapping startup replaced the active supplemental session');
  rejectFirstReady(expectedFailure);
  await firstStart;

  assert.equal(warnings.length, 1, 'WebTransport setup failure remains best effort');
  assert.equal(warnings[0][1], expectedFailure);
  assert.equal(session.active(), null, 'failed WebTransport remained globally active');
  assert.equal(authoritativeWebSocketCloseCalls, 0, 'supplemental setup failure closed the WebSocket');
  assert.ok(authoritativeWebSocket, 'authoritative WebSocket fixture unexpectedly disappeared');

  await session.start();
  assert.equal(constructorCalls, 2, 'failed supplemental session prevented a clean retry');
  assert.equal(session.active(), null, 'normally closed WebTransport remained globally active');
  assert.equal(transports.length, 2);
  assert.equal(authoritativeWebSocketCloseCalls, 0, 'supplemental session closure closed the WebSocket');
}

{
  const drainSources = [
    'drainWebTransportReadable',
    'drainReliableWebTransportStreams',
  ].map(functionSource).join('\n');
  const drainReliableWebTransportStreams = Function(
    `${drainSources}; return drainReliableWebTransportStreams;`,
  )();

  let releaseFirst;
  const firstGate = new Promise((resolve) => { releaseFirst = resolve; });
  const innerReads = [0, 0];
  const innerReleases = [0, 0];
  function reliableStream(index) {
    return {
      readable: {
        getReader() {
          return {
            async read() {
              innerReads[index]++;
              if (innerReads[index] === 1) {
                if (index === 0) await firstGate;
                return { value: new Uint8Array([index]), done: false };
              }
              return { value: undefined, done: true };
            },
            releaseLock() { innerReleases[index]++; },
          };
        },
      },
    };
  }

  const streams = [reliableStream(0), reliableStream(1)];
  let accepted = 0;
  let outerReleased = 0;
  const transport = {
    incomingBidirectionalStreams: {
      getReader() {
        return {
          async read() {
            if (accepted < streams.length) return { value: streams[accepted++], done: false };
            return { value: undefined, done: true };
          },
          releaseLock() { outerReleased++; },
        };
      },
    },
  };

  const draining = drainReliableWebTransportStreams(transport);
  await new Promise(setImmediate);
  assert.equal(accepted, 2, 'both long-lived reliable lanes must be accepted concurrently');
  assert.equal(innerReads[1], 2, 'the second lane must drain while the first remains open');
  releaseFirst();
  await draining;
  assert.deepEqual(innerReleases, [1, 1], 'each reliable stream reader must release its lock');
  assert.equal(outerReleased, 1, 'the incoming stream reader must release its lock');
}

{
  const sequencingSources = [
    'rememberFrameSequence',
    'takeFrameSequence',
    'renderDecodedFrame',
  ].map(functionSource).join('\n');
  const sequencingHarness = Function(
    'MAX_PENDING_FRAME_SEQS',
    `${sequencingSources}
     let pendingFrameSeqs = new Map();
     let renderedFrameSeq = null;
     let decoded = 0;
     const canvas = { width: 4, height: 3 };
     const ctx = { drawImage() {} };
     function syncCursorCanvasSize() { return false; }
     function drawCursor() { throw new Error('cursor redraw unexpectedly reached'); }
     return {
       remember: rememberFrameSequence,
       render: renderDecodedFrame,
       rendered: () => renderedFrameSeq,
       decoded: () => decoded,
     };`,
  )(64);

  const firstTimestamp = sequencingHarness.remember(1000, 7);
  const secondTimestamp = sequencingHarness.remember(2000, 8);
  assert.equal(firstTimestamp, 1000);
  assert.equal(secondTimestamp, 2000);

  // Model WebCodecs consuming the first chunk without emitting a VideoFrame, then emitting the
  // second. FIFO ownership incorrectly reported sequence 7 here; timestamp correlation must use 8.
  let closeCalls = 0;
  sequencingHarness.render({
    timestamp: secondTimestamp,
    displayWidth: 4,
    displayHeight: 3,
    close() { closeCalls++; },
  });
  assert.equal(sequencingHarness.rendered(), 8,
    'a suppressed decoder output shifted ownership to the earlier submitted sequence');
  assert.equal(sequencingHarness.decoded(), 1);
  assert.equal(closeCalls, 1, 'the correlated output frame was not released');
}

console.log('XIPD browser damage fixtures: 20/20 passed');
