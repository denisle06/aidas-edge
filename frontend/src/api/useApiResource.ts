import { useCallback, useEffect, useRef, useState } from 'react';
import { get } from './client';
import { getSnapshotType, useRealtime } from '../realtime/RealtimeProvider';
import type { DataState, LiveEnvelope } from './contracts';
import type { ConnectionState } from '../realtime/RealtimeProvider';

export interface Resource<T> {
  data: T | undefined;
  loading: boolean;
  error: Error | null;
  fetchedAt: number | null;
  refresh: () => Promise<void>;
}

export function isFreshTimestamp(timestamp: string | null | undefined, maxAgeMs = 8000): boolean {
  if (!timestamp) return false;
  const age = Date.now() - Date.parse(timestamp);
  return Number.isFinite(age) && age >= -30000 && age <= maxAgeMs;
}

export function useApiResource<T>(key: string, path: string, snapshotType?: string | null): Resource<T> {
  const [data, setData] = useState<T>();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<Error | null>(null);
  const [fetchedAt, setFetchedAt] = useState<number | null>(null);
  const sequence = useRef(0);
  const lastMessage = useRef(0);
  const hasData = useRef(false);
  const { reconnectCount, messages } = useRealtime();
  const latestMessages = useRef(messages);
  latestMessages.current = messages;

  const refresh = useCallback(async (signal?: AbortSignal) => {
    const currentSequence = ++sequence.current;
    const requestStartedAt = Date.now();
    if (!hasData.current) setLoading(true);
    try {
      let next = await get<T>(path, signal) as T;
      if (currentSequence !== sequence.current) return;
      if (snapshotType) {
        const latest = [...latestMessages.current].reverse().find((message) => getSnapshotType(message.type) === snapshotType);
        if (latest) {
          const restTime = Date.parse((next as { updated_at?: string } | null)?.updated_at ?? '');
          const liveTime = Date.parse((latest.data as { updated_at?: string } | null)?.updated_at ?? '');
          if (Number.isFinite(restTime) && Number.isFinite(liveTime) ? liveTime > restTime : Date.parse(latest.ts) >= requestStartedAt) next = latest.data as T;
        }
      }
      hasData.current = true;
      setData(next);
      setError(null);
      setFetchedAt(Date.now());
    } catch (cause) {
      if (signal?.aborted || currentSequence !== sequence.current) return;
      setError(cause instanceof Error ? cause : new Error('Request failed.'));
    } finally {
      if (!signal?.aborted && currentSequence === sequence.current) setLoading(false);
    }
  }, [path, snapshotType]);
  const refreshResource = useCallback(() => refresh(), [refresh]);

  useEffect(() => {
    const controller = new AbortController();
    void refresh(controller.signal);
    return () => controller.abort();
  }, [key, reconnectCount, refresh]);

  useEffect(() => {
    if (!snapshotType) return;
    for (const message of messages) {
      if (message.seq <= lastMessage.current) continue;
      lastMessage.current = message.seq;
      if (getSnapshotType(message.type) !== snapshotType) continue;
      const incoming = message.data as T;
      hasData.current = true;
      setData((previous) => {
        if (!previous) return incoming;
        const previousTime = Date.parse((previous as { updated_at?: string }).updated_at ?? '');
        const incomingTime = Date.parse((incoming as { updated_at?: string }).updated_at ?? '');
        return Number.isFinite(incomingTime) && Number.isFinite(previousTime) && incomingTime < previousTime ? previous : incoming;
      });
      setFetchedAt(Date.now());
      setError(null);
      setLoading(false);
    }
  }, [messages, snapshotType]);

  return { data, loading, error, fetchedAt, refresh: refreshResource };
}

export function latestMessage<T>(messages: LiveEnvelope[], type: string): LiveEnvelope<T> | undefined {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index].type === type) return messages[index] as LiveEnvelope<T>;
  }
  return undefined;
}

export function resourceState<T>(resource: Resource<T>, connection: ConnectionState): DataState {
  if (!resource.data && resource.loading) return 'loading';
  if (!resource.data && resource.error) return resource.error.message.includes('could not be reached') ? 'unavailable' : 'error';
  if (!resource.data) return 'unavailable';
  if (connection !== 'connected') return 'reconnecting';
  if (resource.error || resource.fetchedAt == null || Date.now() - resource.fetchedAt > 8000) return 'stale';
  return 'valid';
}
