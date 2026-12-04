import { createContext, useContext, useEffect, useMemo, useRef, useState, type PropsWithChildren } from 'react';
import type { AIStatus, AILog, DashboardSnapshot, LiveEnvelope, SyncStatus, SystemHealth, TripSummary } from '../api/contracts';

export type ConnectionState = 'connecting' | 'connected' | 'reconnecting';
export interface DriverAlert { action: 'update' | 'clear'; driver_status?: string; severity?: number | null; message?: string; ts?: string }
interface RealtimeValue {
  connection: ConnectionState;
  reconnectCount: number;
  messages: LiveEnvelope[];
  alert: DriverAlert | null;
}

const RealtimeContext = createContext<RealtimeValue>({ connection: 'connecting', reconnectCount: 0, messages: [], alert: null });
const MAX_MESSAGES = 100;

export function RealtimeProvider({ children }: PropsWithChildren) {
  const [connection, setConnection] = useState<ConnectionState>('connecting');
  const [reconnectCount, setReconnectCount] = useState(0);
  const [messages, setMessages] = useState<LiveEnvelope[]>([]);
  const [alert, setAlert] = useState<DriverAlert | null>(null);
  const generation = useRef(0);

  useEffect(() => {
    let socket: WebSocket | undefined;
    let retryTimer: number | undefined;
    let stopped = false;
    let retries = 0;
    let everConnected = false;
    let bootId: string | null = null;
    let lastSequence = -1;

    const connect = () => {
      if (stopped) return;
      setConnection(everConnected ? 'reconnecting' : 'connecting');
      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      socket = new WebSocket(`${protocol}//${window.location.host}/ws/live`);
      const currentGeneration = ++generation.current;

      socket.onopen = () => {
        if (stopped || currentGeneration !== generation.current) return;
        retries = 0;
        if (everConnected) setReconnectCount((count) => count + 1);
        everConnected = true;
        setAlert(null);
        setConnection('connected');
      };
      socket.onmessage = (event) => {
        let message: LiveEnvelope;
        try { message = JSON.parse(String(event.data)) as LiveEnvelope; } catch { return; }
        if (!message || typeof message.type !== 'string' || typeof message.boot_id !== 'string' || !Number.isFinite(message.seq)) return;
        if (message.boot_id !== bootId) { bootId = message.boot_id; lastSequence = -1; }
        if (message.seq <= lastSequence) return;
        lastSequence = message.seq;
        setMessages((current) => [...current.slice(-(MAX_MESSAGES - 1)), message]);
        if (message.type === 'driver.alert') {
          const next = message.data as DriverAlert;
          setAlert(next.action === 'clear' ? null : next);
        }
      };
      socket.onclose = () => {
        if (stopped || currentGeneration !== generation.current) return;
        setConnection('reconnecting');
        const delay = Math.min(10000, 500 * (2 ** Math.min(retries, 5)));
        retries += 1;
        retryTimer = window.setTimeout(connect, delay);
      };
      socket.onerror = () => socket?.close();
    };

    connect();
    return () => {
      stopped = true;
      if (retryTimer) window.clearTimeout(retryTimer);
      socket?.close();
    };
  }, []);

  const value = useMemo(() => ({ connection, reconnectCount, messages, alert }), [connection, reconnectCount, messages, alert]);
  return <RealtimeContext.Provider value={value}>{children}</RealtimeContext.Provider>;
}

export function useRealtime() { return useContext(RealtimeContext); }

export function getSnapshotType(type: string): string | null {
  return ({
    'dashboard.update': 'dashboard',
    'ai.status': 'ai-status',
    'trip.changed': 'current-trip',
    'sync.update': 'sync-status',
    'health.update': 'system-health',
  } as Record<string, string>)[type] ?? null;
}

export type SnapshotData = DashboardSnapshot | AIStatus | SyncStatus | SystemHealth | TripSummary | AILog | null;
