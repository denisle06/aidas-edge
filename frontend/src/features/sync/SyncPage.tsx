import { useEffect, useState } from 'react';
import { Button, LinearProgress, Typography } from '@mui/material';
import { getPage } from '../../api/client';
import { useApiResource, resourceState } from '../../api/useApiResource';
import type { ConnectionState } from '../../realtime/RealtimeProvider';
import type { CursorPage, SyncBatch, SyncStatus, SystemHealth } from '../../api/contracts';
import { cleanStatus, DataStateNotice, EmptyState, formatBytes, formatDateTime, formatRate, PageHeading, Panel, StatusPill } from '../../components/shared';

export function SyncPage({ connection }: { connection: ConnectionState }) {
  const sync = useApiResource<SyncStatus>('sync-status', 'sync/status', 'sync-status');
  const health = useApiResource<SystemHealth>('system-health', 'system/health', 'system-health');
  const batches = useApiResource<CursorPage<SyncBatch>>('sync-batches', 'sync/batches?limit=50');
  const [olderBatches, setOlderBatches] = useState<SyncBatch[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [loadingOlder, setLoadingOlder] = useState(false);
  const [queueError, setQueueError] = useState<string | null>(null);

  useEffect(() => { if (batches.data) setCursor(batches.data.next_cursor); }, [batches.data]);
  const queue = [...(batches.data?.items ?? []), ...olderBatches];
  const loadOlder = async () => {
    if (!cursor || loadingOlder) return;
    setLoadingOlder(true);
    setQueueError(null);
    try { const page = await getPage<SyncBatch>('sync/batches', cursor); setOlderBatches((items) => [...items, ...page.items]); setCursor(page.next_cursor); }
    catch (error) { setQueueError(error instanceof Error ? error.message : 'Could not load older batches.'); }
    finally { setLoadingOlder(false); }
  };

  const status = sync.data;
  const syncState = resourceState(sync, connection);
  const healthState = resourceState(health, connection);
  const queueState = resourceState(batches, connection);

  return <section className="sync-page page-layout" aria-label="Synchronization and system health">
    <PageHeading eyebrow="EDGE TO PLATFORM" title="Sync & system health" subtitle="Automatic upload status and local device health." />
    {connection !== 'connected' && <DataStateNotice state="stale" compact />}
    <div className="sync-layout">
      <div className="sync-left-column">
        <OverallSyncCard status={status} state={syncState} error={sync.error?.message} onRetry={() => void sync.refresh()} />
        <Panel title="System health" eyebrow={health.data?.updated_at ? `UPDATED ${formatDateTime(health.data.updated_at)}` : 'LOCAL EDGE'} className="health-panel">
          {health.data ? <HealthGrid health={health.data} stale={healthState === 'stale'} /> : healthState === 'loading' ? <DataStateNotice state="loading" compact /> : <DataStateNotice state={healthState} error={health.error?.message} compact onRetry={() => void health.refresh()} />}
        </Panel>
      </div>
      <Panel title="Upload queue" eyebrow="TIME WINDOW · NEWEST FIRST" trailing={<span className="log-count">{queue.length} batches</span>} className="queue-panel">
        <div className="queue-scroll" aria-label="Upload batch history">
          {queueError && <DataStateNotice state="error" error={queueError} compact onRetry={() => void loadOlder()} />}
          {queue.length ? queue.map((batch) => <BatchRow key={batch.batch_id} batch={batch} />) : batches.loading ? <DataStateNotice state="loading" compact />
            : batches.error ? <DataStateNotice state={queueState} error={batches.error.message} compact onRetry={() => void batches.refresh()} />
              : <EmptyState title="No upload batches" detail={status?.status === 'not_configured' && status.pending_count ? 'Records remain on this Edge device until a Platform receiver is configured.' : status?.pending_count ? 'Eligible records are waiting for the next automatic batch.' : 'No batches have been created by the local sync worker.'} />}
        </div>
        <div className="queue-footer">{cursor ? <Button variant="text" onClick={() => void loadOlder()} disabled={loadingOlder}>{loadingOlder ? 'Loading…' : queueError ? 'Retry older batches' : 'Load older batches'}</Button> : <Typography>End of queue history</Typography>}</div>
      </Panel>
    </div>
  </section>;
}

function OverallSyncCard({ status, state, error, onRetry }: { status?: SyncStatus; state: ReturnType<typeof resourceState<SyncStatus>>; error?: string; onRetry: () => void }) {
  if (!status) return <Panel title="Overall synchronization" eyebrow="PLATFORM DELIVERY" className="overall-sync-panel"><DataStateNotice state={state} error={error} compact onRetry={onRetry} /></Panel>;
  const label = syncLabel(status);
  const active = status.status === 'uploading';
  const confirmedComplete = ['completed', 'complete', 'up_to_date'].includes(status.status) && status.pending_count === 0;
  const progress = status.total_bytes > 0 ? Math.max(0, Math.min(confirmedComplete ? 100 : 99, status.acknowledged_bytes / status.total_bytes * 100)) : 0;
  const message = status.status === 'not_configured' ? 'Receiver is not configured. Eligible records remain stored on this Edge device.'
    : status.status === 'offline' || !status.platform_reachable ? 'Platform is not reachable. Local capture and storage continue.'
      : status.status === 'retry_waiting' ? 'The batch will retry automatically.'
        : status.pending_count === 0 ? 'No eligible records are waiting for upload.'
          : status.status === 'pending' ? 'Waiting for the next automatic sync window.'
            : status.status === 'failed' ? 'The last batch failed. Check the batch error and local sync service.'
              : 'The Edge sync worker reports the current batch state.';
  return <Panel title="Overall synchronization" eyebrow="PLATFORM DELIVERY" trailing={<StatusPill label={label} status={status.status} />} className="overall-sync-panel">
    <div className="sync-state-copy"><strong>{label}</strong><span>{message}</span></div>
    {status.total_bytes > 0 || status.active_batch_id ? <>
      <div className="sync-progress-label"><span>{status.acknowledged_bytes === status.total_bytes && active ? 'Acknowledged · awaiting completion' : 'Acknowledged'}</span><strong>{formatBytes(status.acknowledged_bytes)} <i>/</i> {formatBytes(status.total_bytes)}</strong></div>
      <LinearProgress variant="determinate" value={progress} className={`sync-progress ${active ? 'is-active' : ''}`} aria-label={`Acknowledged upload progress ${Math.floor(progress)} percent`} />
    </> : <Typography className="sync-no-batch">{status.pending_count === 0 ? 'No unacknowledged data in the current queue.' : `${status.pending_count} local records are waiting for a batch.`}</Typography>}
    <div className="sync-stats-grid">
      <div><small>UPLOAD RATE</small><strong>{formatRate(status.upload_bps)}</strong></div>
      <div><small>LAST SUCCESSFUL</small><strong>{formatDateTime(status.last_successful_sync_at)}</strong></div>
      <div><small>NEXT SCHEDULED</small><strong>{status.next_scheduled_at ? formatDateTime(status.next_scheduled_at) : 'Not scheduled'}</strong></div>
      <div><small>ELIGIBLE RECORDS</small><strong>{status.pending_count}</strong></div>
    </div>
    {status.transferring_bytes > 0 && <Typography className="transferring-note">Currently transferring {formatBytes(status.transferring_bytes)}; completion waits for durable acknowledgement.</Typography>}
    {status.last_error && <div className="sync-last-error"><strong>Last error</strong><span>{status.last_error}</span></div>}
    {state === 'stale' && <DataStateNotice state="stale" compact />}
  </Panel>;
}

function syncLabel(status: SyncStatus): string {
  if (status.status === 'not_configured') return 'Receiver not configured';
  if (status.status === 'idle' && status.pending_count === 0) return 'Up to date';
  if (status.status === 'pending' && status.pending_count > 0) return 'Waiting for next sync';
  return cleanStatus(status.status);
}

function HealthGrid({ health, stale }: { health: SystemHealth; stale: boolean }) {
  const items: { label: string; value: string; status: string }[] = [
    { label: 'CPU utilization', value: percent(health.cpu_percent), status: health.cpu_percent == null ? 'unknown' : 'available' },
    { label: 'GPU utilization', value: percent(health.gpu_percent), status: health.gpu_percent == null ? 'unknown' : 'available' },
    { label: 'Memory usage', value: percent(health.ram_percent), status: health.ram_percent == null ? 'unknown' : 'available' },
    { label: 'Disk usage', value: percent(health.disk_percent), status: health.disk_percent == null ? 'unknown' : 'available' },
    { label: 'Temperature', value: health.temperature_c == null ? 'N/A' : `${health.temperature_c.toFixed(1)} °C`, status: health.temperature_c == null ? 'unknown' : 'available' },
    { label: 'Network', value: cleanStatus(health.network_status), status: health.network_status ?? 'unknown' },
    { label: 'Platform', value: health.platform_reachable ? 'Reachable' : 'Unreachable', status: health.platform_reachable ? 'available' : 'offline' },
    { label: 'Camera', value: cleanStatus(health.camera_status), status: health.camera_status ?? 'unknown' },
    { label: 'GPS fix', value: cleanStatus(health.gps_status), status: health.gps_status ?? 'unknown' },
  ];
  return <>
    <div className="health-grid">{items.map((item) => <div key={item.label} className={`health-card ${stale ? 'stale' : ''}`}>
      <div className="health-card-head"><span className="health-icon" aria-hidden="true">{healthIcon(item.label)}</span><span className="health-label">{item.label}</span></div>
      <strong>{item.value}</strong><StatusPill label={stale ? 'Stale' : cleanStatus(item.status)} status={stale ? 'stale' : item.status} />
    </div>)}</div>
    <div className="health-footnote"><span>Network availability and Platform reachability are separate checks.</span><span>GPS · {health.gps_status === 'simulated' ? 'simulated source, not a physical fix' : cleanStatus(health.telemetry_source)}</span></div>
  </>;
}

function percent(value: number | null): string { return value == null || !Number.isFinite(value) ? 'N/A' : `${value.toFixed(0)}%`; }
function healthIcon(label: string): string { return ({ 'CPU utilization': '▥', 'GPU utilization': '▧', 'Memory usage': '▤', 'Disk usage': '▰', Temperature: '⌁', Network: '⌘', Platform: '⇄', Camera: '◉', 'GPS fix': '⌖' } as Record<string, string>)[label] ?? '·'; }

function BatchRow({ batch }: { batch: SyncBatch }) {
  return <article className="batch-row">
    <div className="batch-row-top"><strong>{formatLocalWindow(batch.window_start, batch.window_end)}</strong><StatusPill label={cleanStatus(batch.status)} status={batch.status} /></div>
    <div className="batch-meta"><span>{formatBytes(batch.total_bytes)}</span><span>{batch.retry_count} retries</span></div>
    <div className="batch-progress-label"><span>Acknowledged</span><span>{formatBytes(batch.acknowledged_bytes)} / {formatBytes(batch.total_bytes)}</span></div>
    <LinearProgress variant="determinate" value={batch.total_bytes ? Math.max(0, Math.min(batch.status === 'completed' ? 100 : 99, batch.acknowledged_bytes / batch.total_bytes * 100)) : 0} className="batch-progress" />
    <small className="batch-window-exact">{formatDateTime(batch.window_start)} — {formatDateTime(batch.window_end)}</small>
    {batch.last_error && <div className="batch-error" title={batch.last_error}>{batch.last_error}</div>}
  </article>;
}

function formatLocalWindow(start: string, end: string): string {
  const day = new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric' });
  const time = new Intl.DateTimeFormat(undefined, { hour: '2-digit', minute: '2-digit' });
  const a = new Date(start), b = new Date(end);
  if (Number.isNaN(a.getTime()) || Number.isNaN(b.getTime())) return 'Unknown window';
  return `${day.format(a)} · ${time.format(a)}–${time.format(b)}`;
}
