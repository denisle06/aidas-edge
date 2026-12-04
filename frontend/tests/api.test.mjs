import assert from 'node:assert/strict';
import { afterEach, test } from 'node:test';
import { ApiError, endTrip, getPage, request, startTrip } from '../src/api/client.ts';

const originalFetch = globalThis.fetch;
afterEach(() => { globalThis.fetch = originalFetch; });

test('request uses the same-origin API prefix and decodes JSON', async () => {
  globalThis.fetch = async (input, init) => {
    assert.equal(input, '/api/dashboard');
    assert.equal(init.headers.Accept, 'application/json');
    return new Response('{"speed_kmh":0}', { headers: { 'Content-Type': 'application/json' } });
  };

  assert.deepEqual(await request('/dashboard'), { speed_kmh: 0 });
});

test('request preserves backend error codes and messages', async () => {
  globalThis.fetch = async () => new Response(JSON.stringify({ error: { code: 'conflict', message: 'An active trip already exists.' } }), { status: 409, headers: { 'Content-Type': 'application/json' } });

  await assert.rejects(request('trips/start'), (error) => error instanceof ApiError && error.status === 409 && error.code === 'conflict' && error.message === 'An active trip already exists.');
});

test('cursor pagination keeps opaque cursors encoded in the request URL', async () => {
  globalThis.fetch = async (input) => {
    assert.equal(input, '/api/trips?limit=50&cursor=opaque%2Fcursor%2Bvalue');
    return new Response('{"items":[],"next_cursor":null}', { headers: { 'Content-Type': 'application/json' } });
  };

  assert.deepEqual(await getPage('/trips', 'opaque/cursor+value'), { items: [], next_cursor: null });
});

test('manual trip start posts the backend request contract and keeps the returned summary', async () => {
  const summary = { trip_uuid: 'trip-123', driver_id: 'D001', status: 'active' };
  globalThis.fetch = async (input, init) => {
    assert.equal(input, '/api/trips/start');
    assert.equal(init.method, 'POST');
    assert.equal(init.headers['Content-Type'], 'application/json');
    const body = JSON.parse(init.body);
    assert.equal(body.driver_id, 'D001');
    assert.match(body.request_id, /^[0-9a-f-]{36}$/i);
    return new Response(JSON.stringify(summary), { headers: { 'Content-Type': 'application/json' } });
  };

  assert.deepEqual(await startTrip('D001'), summary);
});

test('manual trip end targets the current trip with its stable request id', async () => {
  const summary = { trip_uuid: 'trip-123', driver_id: 'D001', status: 'completed' };
  globalThis.fetch = async (input, init) => {
    assert.equal(input, '/api/trips/end');
    assert.equal(init.method, 'POST');
    assert.deepEqual(JSON.parse(init.body), { request_id: 'end-request-1', trip_uuid: 'trip-123' });
    return new Response(JSON.stringify(summary), { headers: { 'Content-Type': 'application/json' } });
  };

  assert.deepEqual(await endTrip('trip-123', 'end-request-1'), summary);
});

test('unreachable local Edge API is an explicit unavailable error', async () => {
  globalThis.fetch = async () => { throw new TypeError('network down'); };

  await assert.rejects(request('system/health'), (error) => error instanceof ApiError && error.status === 0 && error.code === 'edge_unreachable');
});
