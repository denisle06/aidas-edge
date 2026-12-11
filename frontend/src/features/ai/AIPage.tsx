import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Alert, Autocomplete, Button, Chip, TextField, Typography } from '@mui/material';
import { getPage, startTrip, endTrip } from '../../api/client';
import { useApiResource, isFreshTimestamp, resourceState } from '../../api/useApiResource';
import type { AIStatus, AILog, CursorPage } from '../../api/contracts';
import type { ConnectionState } from '../../realtime/RealtimeProvider';
import { useRealtime } from '../../realtime/RealtimeProvider';
import { cleanStatus, DataStateNotice, EmptyState, formatLocalTime, PageHeading, Panel, StatusPill } from '../../components/shared';
import { BrowserCamera } from './BrowserCamera';

export function AIPage({ connection }: { connection: ConnectionState }) {
  const drivers = useApiResource<{short_id:string}[]>('ai-drivers','drivers');
  const [selectedDriver,setSelectedDriver] = useState('');
  const [tripError,setTripError] = useState('');
  const [changingTrip,setChangingTrip] = useState(false);
  const statusResource = useApiResource<AIStatus>('ai-status', 'ai/status', 'ai-status');
  const tripId = statusResource.data?.trip_uuid;
  const eventsPath = `ai/events${tripId ? `?trip_uuid=${encodeURIComponent(tripId)}` : ''}`;
  const logsResource = useApiResource<CursorPage<AILog>>(`ai-events-${tripId || ''}`, eventsPath);
  const { messages } = useRealtime();
  const [olderLogs, setOlderLogs] = useState<AILog[]>([]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [loadingOlder, setLoadingOlder] = useState(false);
  const [olderError, setOlderError] = useState<string | null>(null);
  const [cameraFailed, setCameraFailed] = useState(false);
  const logScroll = useRef<HTMLDivElement>(null);
  const previousScroll = useRef({ height: 0, top: 0, firstId: '' });

  useEffect(() => { if (logsResource.data) setNextCursor(logsResource.data.next_cursor); }, [logsResource.data]);
  useEffect(() => {
    if (connection === 'connected' && statusResource.data?.camera_status === 'available') setCameraFailed(false);
  }, [connection, statusResource.data?.camera_status]);

  useEffect(() => {setOlderLogs([]);},[tripId]);
  const liveLogs = useMemo(() => messages.filter((message) => message.type === 'ai.event').map((message) => message.data as {event_id:string;trip_uuid:string;ts:string;type:string;detail:string;severity:number;source:string}).filter((event) => event.trip_uuid === tripId && event.source === 'edge-dms').map((event) => ({
    log_id:event.event_id,event_id:event.event_id,trip_uuid:event.trip_uuid,ts:event.ts,
    message:event.detail || event.type,level:event.severity === 3 ? 'ERROR' : 'WARNING',source:event.source,
  })), [messages,tripId]);
  const rows = useMemo(() => {
    const unique = new Map<string, AILog>();
    for (const row of [...(logsResource.data?.items ?? []), ...olderLogs, ...liveLogs]) if (row?.log_id) unique.set(row.log_id, row);
    return [...unique.values()].sort((a, b) => Date.parse(b.ts) - Date.parse(a.ts) || b.log_id.localeCompare(a.log_id));
  }, [logsResource.data, olderLogs, liveLogs]);

  useLayoutEffect(() => {
    const node = logScroll.current;
    if (!node) return;
    const old = previousScroll.current;
    const firstId = rows[0]?.log_id ?? '';
    if (old.height && old.top > 4 && firstId !== old.firstId) node.scrollTop = old.top + Math.max(0, node.scrollHeight - old.height);
    previousScroll.current = { height: node.scrollHeight, top: node.scrollTop, firstId };
  }, [rows]);

  const loadOlder = async () => {
    if (!nextCursor || loadingOlder) return;
    setLoadingOlder(true);
    setOlderError(null);
    try {
      const page = await getPage<AILog>(eventsPath, nextCursor);
      setOlderLogs((current) => [...current, ...page.items]);
      setNextCursor(page.next_cursor);
    } catch (error) {
      setOlderError(error instanceof Error ? error.message : 'Could not load older logs.');
    } finally { setLoadingOlder(false); }
  };

  const status = statusResource.data;
  const changeTrip = async () => {
    setChangingTrip(true); setTripError('');
    try {
      if (status?.trip_uuid) await endTrip(status.trip_uuid,crypto.randomUUID());
      else await startTrip(selectedDriver || undefined);
      await statusResource.refresh();
    } catch (cause) {setTripError(cause instanceof Error ? cause.message : 'Trip update failed');}
    finally {setChangingTrip(false);}
  };
  const current = Boolean(status && isFreshTimestamp(status.updated_at, 5000) && connection === 'connected');
  const apiState = resourceState(statusResource, connection);
  const cameraAvailable = current && status?.camera_status === 'available' && !cameraFailed;
  const driverStatus = current ? status?.driver_status ?? 'unknown' : 'unknown';
  const confidence = current && status?.confidence != null ? `${(status.confidence * 100).toFixed(0)}%` : '—';
  const behaviorState = current ? status?.behavior_model_status ?? 'unknown' : 'stale';
  const drowsinessModelState = current ? status?.drowsiness_model_status ?? 'unknown' : 'stale';
  const drowsinessState = current && status?.drowsiness_face_detected === true ? status?.drowsiness_state ?? 'unknown' : 'unknown';
  const drowsinessConfidence = current && status?.drowsiness_face_detected === true && status?.drowsiness_confidence != null
    ? `${(status.drowsiness_confidence * 100).toFixed(0)}%` : '—';
  const behaviorDetails = !current
    ? 'Waiting for a current result'
    : behaviorState === 'available'
      ? `${status?.behavior_provider || '—'} · ${status?.behavior_inference_fps?.toFixed(1) ?? '—'} FPS · ${status?.behavior_latency_ms?.toFixed(0) ?? '—'} ms · ${status?.behavior_detections?.length ?? 0} detections`
      : cleanStatus(status?.behavior_unavailable_reason || behaviorState);
  const drowsinessDetails = !current
    ? 'Waiting for a current result'
    : drowsinessModelState !== 'available'
      ? cleanStatus(status?.drowsiness_unavailable_reason || drowsinessModelState)
      : status?.drowsiness_face_detected === false
        ? 'No face detected · cannot assess'
        : status?.drowsiness_face_detected !== true
          ? 'Waiting for a current face result'
          : `${status?.drowsiness_provider || '—'} · ${status?.drowsiness_inference_fps?.toFixed(1) ?? '—'} FPS · ${status?.drowsiness_latency_ms?.toFixed(0) ?? '—'} ms · ${drowsinessConfidence} confidence`;
  const cameraMessage = cameraFailed ? 'Camera preview could not be opened.'
    : !current ? 'Camera status is stale; waiting for a current local update.'
      : status?.camera_status !== 'available' ? cleanStatus(status?.camera_unavailable_reason || status?.camera_status || 'Camera unavailable')
        : 'Preview is live from the local camera.';

  return <section className="ai-page page-layout" aria-label="AI monitor">
    <PageHeading eyebrow="DRIVER MONITORING" title="AI camera & status" subtitle="Behavior detections and YuNet/EfficientNet drowsiness output from the local Edge device. Prototype models are not safety validated."
      action={<StatusPill label={current ? (status?.model_status === 'available' ? 'Both pipelines ready' : status?.model_status === 'partial' ? 'Partial model availability' : cleanStatus(status?.model_status)) : 'Status stale'} status={current ? (status?.model_status === 'available' ? 'available' : status?.model_status === 'partial' ? 'warning' : status?.model_status ?? 'unknown') : 'stale'} />} />
    <DataStateNotice state={apiState} error={statusResource.error?.message} compact onRetry={() => void statusResource.refresh()} />
    <div className="monitor-toolbar">
      <Autocomplete className="driver-picker" size="small" disableClearable options={['',...(drivers.data || []).map((driver) => driver.short_id)]}
        value={status?.trip_uuid ? status.driver_id || '' : selectedDriver} disabled={Boolean(status?.trip_uuid) || changingTrip}
        getOptionLabel={(option) => option || 'Configured driver'} onChange={(_,value) => setSelectedDriver(value)}
        renderOption={(props,option) => {const {key,...attributes}=props; return <li key={key} {...attributes}><span className="driver-option-avatar">{option ? option.slice(0,2).toUpperCase() : 'D'}</span><span>{option || 'Configured driver'}</span></li>;}}
        renderInput={(params) => <TextField {...params} label="Driver" helperText={status?.trip_uuid ? 'Linked to this trip' : 'Search and choose a driver'} />} />
      <div className="monitor-risk"><span>{status?.fatigue_risk_source === 'simulator' ? 'Simulated fatigue risk' : 'Fatigue risk'}</span><strong>{status?.fatigue_risk_score == null ? '—' : status.fatigue_risk_score.toFixed(1)}<small> / 100</small></strong><Chip size="small" variant="outlined" label={status?.fatigue_risk_level || 'Awaiting inference'} /></div>
      {status?.trip_uuid && status.recording?.trip_uuid === status.trip_uuid &&
        <Chip size="small" label={`Recorder · ${current ? cleanStatus(status.recording.status) : 'Status stale'}`} title={status.recording.error || undefined} />}
      <Button variant="contained" color={status?.trip_uuid ? 'error' : 'primary'} disabled={changingTrip} onClick={() => void changeTrip()}>{changingTrip ? 'Updating trip…' : status?.trip_uuid ? 'End trip' : 'Start trip'}</Button>
    </div>
    {tripError && <Typography color="error">{tripError}</Typography>}
    {status?.live_sync?.last_error && <Alert severity="warning" className="live-sync-notice">{status.live_sync.last_error}</Alert>}
    <div className="ai-layout">
      <div className="ai-camera-column">
        <Panel title="Live camera" eyebrow="LOCAL PREVIEW" trailing={<span className="model-badge">{status?.model_name || 'YOLO26n'}{status?.model_version ? ` · ${status.model_version}` : ''}</span>} className="camera-panel">
          {(!status || status.camera_source === 'browser-camera' || status.camera_status !== 'available') && <BrowserCamera autoStart={Boolean(status && status.camera_source !== 'simulator')} detections={current ? [...(status?.behavior_detections || []),...(status?.drowsiness_detections || [])] : []} />}
          <div className={`camera-view ${cameraAvailable ? 'has-camera' : ''}`} style={{display:status?.camera_source === 'browser-camera' ? 'none' : undefined}}>
            {cameraAvailable ? <img src="/api/camera/stream" alt="Live camera preview with detections from the matching inference frame" onError={() => setCameraFailed(true)} />
              : <EmptyState title={cameraFailed ? 'Preview unavailable' : !current ? 'Camera status stale' : cleanStatus(status?.camera_status || 'Camera unavailable')} detail={cameraMessage} action={cameraFailed ? <Button variant="outlined" size="small" onClick={() => setCameraFailed(false)}>Retry preview</Button> : undefined} />}
            {cameraAvailable && <div className="camera-live-tag"><span /> LIVE</div>}
          </div>
          <div className="ai-status-strip">
            <div className="ai-driver-state"><small>DRIVER STATUS</small><strong className={driverStatus}>{cleanStatus(driverStatus)}</strong><span>{current && status?.source ? `Source · ${status.source}` : 'Current result unavailable'}</span></div>
            <div className="ai-mini-metric"><small>CONFIDENCE</small><strong>{confidence}</strong><span>Detection confidence · not a safety probability</span></div>
          </div>
          <div className="ai-inference-row">
            <div className="ai-pipeline-metric">
              <small>BEHAVIOR · {status?.behavior_model_name || 'YOLO26n'}</small>
              <strong>{cleanStatus(behaviorState)}</strong>
              <span>{behaviorDetails}</span>
            </div>
            <div className="ai-pipeline-metric">
              <small>DROWSINESS · {status?.face_detector_name || 'YuNet'} + {status?.drowsiness_model_name || 'EfficientNet-B0'}</small>
              <strong>{drowsinessModelState === 'available' && status?.drowsiness_face_detected === false ? 'No face · UNKNOWN' : cleanStatus(drowsinessState)}</strong>
              <span>{drowsinessDetails}</span>
            </div>
          </div>
          <div className="inference-caption">Live model outputs only. Eyes-open and behavior detections are not a safety guarantee; missing/stale/no-face results remain Unknown.</div>
        </Panel>
      </div>
      <Panel title="AI logs" eyebrow="LATEST FIRST" trailing={<span className="log-count">{rows.length} shown</span>} className="logs-panel">
        <div className="logs-scroll" ref={logScroll} aria-label="AI log history">
          {rows.length ? rows.map((row) => <LogRow key={row.log_id} row={row} />) : logsResource.loading
            ? <DataStateNotice state="loading" compact />
            : logsResource.error ? <DataStateNotice state={resourceState(logsResource, connection)} error={logsResource.error.message} compact onRetry={() => void logsResource.refresh()} />
              : <EmptyState title="No AI logs" detail="State changes, warnings and errors will appear here." />}
        </div>
        <div className="logs-footer">
          {olderError && <Typography className="log-pagination-error" role="alert">{olderError}</Typography>}
          {logsResource.data?.next_cursor || nextCursor ? <Button variant="text" onClick={() => void loadOlder()} disabled={loadingOlder}>{loadingOlder ? 'Loading…' : olderError ? 'Retry older logs' : 'Load older logs'}</Button> : <Typography>End of log history</Typography>}
          {connection !== 'connected' && <StatusPill label="Stale connection" status="stale" />}
        </div>
      </Panel>
    </div>
  </section>;
}

function LogRow({ row }: { row: AILog }) {
  const level = row.level.toLowerCase();
  const badge = level === 'error' || level === 'critical' ? 'ERROR' : level === 'warning' || level === 'warn' ? 'WARN' : 'INFO';
  return <article className={`log-row ${badge.toLowerCase()}`}>
    <div className="log-row-top"><time dateTime={row.ts}>{formatLocalTime(row.ts, { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</time><span>{badge}</span></div>
    <Typography>{row.message}</Typography>
  </article>;
}
