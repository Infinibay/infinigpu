// Focused browser endpoint regression for secure-page transport selection.
// Run with: node client/infinipixel-endpoint.test.mjs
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
  'canonicalEndpointHost',
  'canonicalEndpointPort',
  'canonicalWebTransportPath',
  'canonicalSha256Fingerprint',
  'parseTransportQuery',
  'websocketEndpoint',
  'webTransportEndpoint',
  'escapeHtml',
  'connectionErrorMessage',
  'transportConfigurationErrorMessage',
  'disconnectMessage',
  'bootstrapTransport',
].map(functionSource).join('\n');
const {
  parseTransportQuery,
  websocketEndpoint,
  webTransportEndpoint,
  connectionErrorMessage,
  transportConfigurationErrorMessage,
  disconnectMessage,
  bootstrapTransport,
} = Function(
  `${browserFunctions}; return {
    parseTransportQuery, websocketEndpoint, webTransportEndpoint,
    connectionErrorMessage, transportConfigurationErrorMessage, disconnectMessage,
    bootstrapTransport,
  };`,
)();

function transportQuery(query, pageHost = 'page.example') {
  return parseTransportQuery(new URLSearchParams(query), { hostname: pageHost });
}

assert.deepEqual(
  transportQuery(''),
  { host: 'page.example', port: '8090', wtPort: null, wtPath: '/', wtFingerprint: null },
  'omitted transport parameters must retain page-host and development-port defaults',
);
for (const [query, expected] of [
  ['host=gpu.example&port=9001&wtport=9443', { host: 'gpu.example', port: '9001', wtPort: '9443', wtPath: '/', wtFingerprint: null }],
  ['host=192.0.2.10&port=1', { host: '192.0.2.10', port: '1', wtPort: null, wtPath: '/', wtFingerprint: null }],
  ['host=%5B2001%3Adb8%3A%3A1%5D&port=65535', { host: '[2001:db8::1]', port: '65535', wtPort: null, wtPath: '/', wtFingerprint: null }],
  ['host=2001%3Adb8%3A%3A2&port=8090', { host: '[2001:db8::2]', port: '8090', wtPort: null, wtPath: '/', wtFingerprint: null }],
]) {
  assert.deepEqual(transportQuery(query), expected, `valid transport query rejected: ${query}`);
}

for (const query of [
  'host=&port=8090',
  'host=gpu.example%3A443&port=8090',
  'host=user%40gpu.example&port=8090',
  'host=gpu.example%2Fpath&port=8090',
  'host=gpu.example&host=other.example&port=8090',
  'host=gpu.example&port=',
  'host=gpu.example&port=0',
  'host=gpu.example&port=08090',
  'host=gpu.example&port=65536',
  'host=gpu.example&port=9001%3Fx%3D1',
  'host=gpu.example&port=9001&wtport=-1',
  'host=gpu.example&port=9001&wtport=9443&wtport=9444',
  'wtpath=',
  'wtpath=damage',
  'wtpath=%2F%2Fevil.example%2Fdamage',
  'wtpath=%2F.%2Fdamage',
  'wtpath=%2F..%2Fdamage',
  'wtpath=%2Fdamage%3Fmode%3Draw',
  'wtpath=%2Fdamage%23fragment',
  'wtpath=%2Fdamage&wtpath=%2Fother',
  'fingerprint=',
  'fingerprint=0011',
  'fingerprint=00%3A11%3A22%3A33%3A44%3A55%3A66%3A77%3A88%3A99%3Aaa%3Abb%3Acc%3Add%3Aee%3Aff%3A00%3A11%3A22%3A33%3A44%3A55%3A66%3A77%3A88%3A99%3Aaa%3Abb%3Acc%3Add%3Aee%3Aff',
  'fingerprint=gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg',
  'fingerprint=0000000000000000000000000000000000000000000000000000000000000000&fingerprint=1111111111111111111111111111111111111111111111111111111111111111',
]) {
  assert.throws(
    () => transportQuery(query),
    TypeError,
    `malformed transport query did not fail closed: ${query}`,
  );
}

const lowerFingerprint = '0123456789abcdef'.repeat(4);
const upperFingerprint = lowerFingerprint.toUpperCase();
for (const [query, expectedPath, expectedFingerprint] of [
  ['wtpath=%2Fdamage%2Fv1', '/damage/v1', null],
  [`wtpath=/damage_v1-~!$&fingerprint=${lowerFingerprint}`, '/damage_v1-~!$', lowerFingerprint],
  [`wtpath=/nested/path&fingerprint=${upperFingerprint}`, '/nested/path', upperFingerprint],
]) {
  const parsed = transportQuery(query);
  assert.equal(parsed.wtPath, expectedPath, `valid WebTransport path changed: ${query}`);
  assert.equal(parsed.wtFingerprint, expectedFingerprint, `valid SHA-256 pin changed: ${query}`);
}
assert.equal(
  webTransportEndpoint('[2001:db8::1]', '9443', '/damage/v1'),
  'https://[2001:db8::1]:9443/damage/v1',
  'validated WebTransport endpoint parts must be combined without further normalization',
);

const secureEndpoint = websocketEndpoint({ protocol: 'https:' }, 'gpu.example', 9001);
assert.equal(
  secureEndpoint,
  'wss://gpu.example:9001',
  'HTTPS pages must not create a mixed-content WebSocket',
);
assert.equal(
  websocketEndpoint({ protocol: 'http:' }, '127.0.0.1', 9001),
  'ws://127.0.0.1:9001',
  'HTTP development pages must retain plain WebSocket',
);
assert.equal(
  connectionErrorMessage(secureEndpoint),
  'Cannot reach <code>wss://gpu.example:9001</code>.',
  'connection errors must report the same endpoint passed to WebSocket',
);
assert.equal(
  connectionErrorMessage('wss://gpu.example/<script>alert(1)</script>?x=1&y=2'),
  'Cannot reach <code>wss://gpu.example/&lt;script&gt;alert(1)&lt;/script&gt;?x=1&amp;y=2</code>.',
  'endpoint diagnostics must escape data before innerHTML rendering',
);
assert.equal(
  disconnectMessage('8090'),
  'Disconnected. Is <code>infinigpu-pixel-demo</code> running on port 8090?',
  'normal disconnect diagnostics must preserve the configured port',
);
assert.equal(
  disconnectMessage('8090?<img src=x onerror="alert(1)">&next=1'),
  'Disconnected. Is <code>infinigpu-pixel-demo</code> running on port 8090?&lt;img src=x onerror=&quot;alert(1)&quot;&gt;&amp;next=1?',
  'disconnect diagnostics must escape query-controlled ports before innerHTML rendering',
);
assert.equal(
  transportConfigurationErrorMessage(new TypeError('<img src=x onerror="alert(1)">&bad=1')),
  'Invalid transport configuration: <code>&lt;img src=x onerror=&quot;alert(1)&quot;&gt;&amp;bad=1</code>.',
  'configuration diagnostics must escape parser errors before innerHTML rendering',
);

function bootstrap(query, webSocketError = null) {
  const webSockets = [];
  const webTransports = [];
  const diagnostics = [];
  class FakeWebSocket {
    constructor(endpoint) {
      if (webSocketError !== null) throw webSocketError;
      this.endpoint = endpoint;
      webSockets.push(endpoint);
    }
  }
  class FakeWebTransport {
    constructor(endpoint) { webTransports.push(endpoint); }
  }
  const result = bootstrapTransport(
    new URLSearchParams(query),
    { hostname: 'page.example', protocol: 'https:' },
    FakeWebSocket,
    (message) => diagnostics.push(message),
  );
  // This mirrors the production guard: the supplemental transport is started only
  // after a successful bootstrap returned validated configuration and a WebSocket.
  if (result !== null && result.transportQuery.wtPort !== null) {
    new FakeWebTransport(webTransportEndpoint(
      result.transportQuery.host,
      result.transportQuery.wtPort,
      result.transportQuery.wtPath,
    ));
  }
  return { result, webSockets, webTransports, diagnostics };
}

{
  const started = bootstrap('host=gpu.example&port=9001&wtport=9443&wtpath=/damage');
  assert.notEqual(started.result, null, 'valid configuration must start normally');
  assert.deepEqual(started.webSockets, ['wss://gpu.example:9001']);
  assert.deepEqual(started.webTransports, ['https://gpu.example:9443/damage']);
  assert.deepEqual(started.diagnostics, []);
}
{
  const rejected = bootstrap(
    'host=gpu.example&port=9001&wtport=9443',
    new DOMException('<img src=x onerror="alert(1)">', 'SecurityError'),
  );
  assert.equal(rejected.result, null, 'a synchronous WebSocket failure must abort bootstrap');
  assert.deepEqual(rejected.webSockets, [], 'a throwing WebSocket constructor reported a socket');
  assert.deepEqual(rejected.webTransports, [], 'WebTransport started after WebSocket construction failed');
  assert.deepEqual(
    rejected.diagnostics,
    ['Cannot reach <code>wss://gpu.example:9001</code>.'],
    'constructor failures must render one safe endpoint diagnostic without exposing exception markup',
  );
}
{
  const rejected = bootstrap('host=gpu.example&host=%3Cimg%20src=x%20onerror=alert(1)%3E&wtport=9443');
  assert.equal(rejected.result, null, 'malformed configuration must abort bootstrap');
  assert.deepEqual(rejected.webSockets, [], 'invalid configuration constructed a WebSocket');
  assert.deepEqual(rejected.webTransports, [], 'invalid configuration constructed a WebTransport');
  assert.deepEqual(
    rejected.diagnostics,
    ['Invalid transport configuration: <code>Repeated transport parameter: host</code>.'],
    'invalid configuration must render one escaped diagnostic',
  );
}
assert.match(
  html,
  /const transportBootstrap = bootstrapTransport\([\s\S]*?const ws = transportBootstrap\?\.ws \?\? null;/,
  'production startup must obtain WebSocket state exclusively through guarded bootstrap',
);
assert.match(
  html,
  /ws\.onerror = \(\) => \{[^}]*connectionErrorMessage\(wsEndpoint\)/,
  'WebSocket errors must diagnose that same endpoint',
);
assert.match(
  html,
  /function handleWebSocketClose\(\) \{[^}]*show\(disconnectMessage\(port\)\)/,
  'WebSocket close handling must use the escaped disconnect diagnostic',
);
assert.match(
  html,
  /if \(ws !== null\) \{\s*ws\.onclose = handleWebSocketClose;\s*void startDamageTransport\(\);/,
  'WebTransport startup must remain inside the successful WebSocket bootstrap guard',
);
assert.match(
  html,
  /new WebTransport\(webTransportEndpoint\(host, wtPort, wtPath\), options\)/,
  'WebTransport must use only the validated HTTPS endpoint parts',
);

console.log('browser endpoint fixtures: 59/59 passed');
