import type { APIErrorEnvelope, CursorPage, TripSummary } from './contracts';

export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly details?: unknown;

  constructor(code: string, message: string, status: number, details?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path.startsWith('/api/') ? path : `/api/${path.replace(/^\//, '')}`, {
      ...init,
      headers: { Accept: 'application/json', ...(init?.body ? { 'Content-Type': 'application/json' } : {}), ...init?.headers },
    });
  } catch {
    throw new ApiError('edge_unreachable', 'The local Edge API could not be reached.', 0);
  }
  if (!response.ok) {
    let envelope: APIErrorEnvelope | undefined;
    try { envelope = await response.json() as APIErrorEnvelope; } catch { /* response may be non-JSON */ }
    throw new ApiError(envelope?.error?.code ?? 'request_error', envelope?.error?.message ?? `Request failed (${response.status}).`, response.status, envelope?.error?.details);
  }
  return response.json() as Promise<T>;
}

export function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  return request<T>(path, { signal });
}

export function getPage<T>(path: string, cursor?: string | null, signal?: AbortSignal): Promise<CursorPage<T>> {
  const query = new URLSearchParams({ limit: '50' });
  if (cursor) query.set('cursor', cursor);
  return get<CursorPage<T>>(`${path}${path.includes('?') ? '&' : '?'}${query.toString()}`, signal);
}

export function startTrip(driverId?: string): Promise<TripSummary> {
  return request<TripSummary>('trips/start', {
    method: 'POST',
    body: JSON.stringify({ request_id: crypto.randomUUID(), ...(driverId ? { driver_id: driverId } : {}) }),
  });
}

export function endTrip(tripUuid: string, requestId: string): Promise<TripSummary> {
  return request<TripSummary>('trips/end', { method: 'POST', body: JSON.stringify({ request_id: requestId, trip_uuid: tripUuid }) });
}
