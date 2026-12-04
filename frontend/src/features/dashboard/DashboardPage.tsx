import { useEffect, useRef, useState } from 'react';
import { Typography } from '@mui/material';
import type { DashboardSnapshot } from '../../api/contracts';
import type { Resource } from '../../api/useApiResource';
import { isFreshTimestamp, resourceState } from '../../api/useApiResource';
import type { ConnectionState } from '../../realtime/RealtimeProvider';
import { formatDuration, MetricCard, PageHeading, StatusPill, DataStateNotice } from '../../components/shared';

export function DashboardPage({ resource, connection }: { resource: Resource<DashboardSnapshot>; connection: ConnectionState }) {
  const snapshot = resource.data;
  const fresh = Boolean(snapshot && isFreshTimestamp(snapshot.updated_at, 5000) && connection === 'connected');
  const [tick, setTick] = useState(0);
  const durationAnchor = useRef({ duration: snapshot?.duration_seconds ?? 0, monotonic: performance.now(), updatedAt: snapshot?.updated_at });

  useEffect(() => {
    durationAnchor.current = { duration: snapshot?.duration_seconds ?? 0, monotonic: performance.now(), updatedAt: snapshot?.updated_at };
  }, [snapshot?.updated_at, snapshot?.duration_seconds]);
  useEffect(() => {
    const timer = window.setInterval(() => setTick((value) => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, []);

  const active = snapshot?.trip_status === 'active';
  const liveDuration = active && fresh
    ? durationAnchor.current.duration + Math.max(0, (performance.now() - durationAnchor.current.monotonic) / 1000)
    : snapshot?.duration_seconds;
  const duration = snapshot?.trip_status === 'idle' ? '00:00:00' : formatDuration(liveDuration);
  const driverStatus = fresh ? snapshot?.driver_status ?? 'unknown' : 'unknown';
  const driverLabel = driverStatus === 'dangerous' ? 'DANGER' : driverStatus === 'warning' ? 'ATTENTION' : driverStatus.toUpperCase();
  const state = resourceState(resource, connection);
  void tick;

  return <section className="dashboard-page page-layout" aria-label="Dashboard">
    <PageHeading eyebrow="LIVE VEHICLE" title="Vehicle overview" subtitle="A quick read on this trip and driver state."
      action={<StatusPill label={active ? 'Trip in progress' : snapshot?.trip_status === 'interrupted' ? 'Trip interrupted' : 'No active trip'} status={active ? 'active' : snapshot?.trip_status ?? 'unknown'} />} />
    <DataStateNotice state={state} error={resource.error?.message} compact onRetry={() => void resource.refresh()} />
    <div className="dashboard-grid">
      <MetricCard label="Vehicle speed" value={fresh && snapshot?.speed_kmh != null ? snapshot.speed_kmh.toFixed(0) : '—'} unit={fresh && snapshot?.speed_kmh != null ? 'km/h' : undefined} note={fresh && snapshot?.source ? `Source · ${snapshot.source}` : 'GPS reading unavailable'} accent="red" icon="↗" />
      <MetricCard label="Driver status" value={driverLabel} note={!fresh ? 'Current result unavailable' : driverStatus === 'unknown' ? (snapshot?.source === 'simulator' ? 'No current validated model result' : 'No current model match') : 'Current model output · not a safety guarantee'} accent={driverStatus === 'attentive' ? 'green' : driverStatus === 'warning' || driverStatus === 'dangerous' ? 'amber' : 'indigo'} icon="◉" />
      <MetricCard label="Trip duration" value={duration} note={active ? fresh ? 'Elapsed trip time' : 'Last known elapsed time' : 'Idle · no active trip'} accent="indigo" icon="◷" />
      <MetricCard label="Distance" value={snapshot?.distance_km != null && state !== 'unavailable' && state !== 'error' ? snapshot.distance_km.toFixed(1) : '—'} unit={snapshot?.distance_km != null && state !== 'unavailable' && state !== 'error' ? 'km' : undefined} note={active ? 'Trip distance' : 'No active trip'} accent="green" icon="⌁" />
    </div>
    {snapshot?.source === 'simulator' && <Typography className="dashboard-source-note">Telemetry source: simulator</Typography>}
  </section>;
}
