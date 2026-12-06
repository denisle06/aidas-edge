import { useEffect, useMemo, useRef, useState } from 'react';
import { Alert, Autocomplete, Button, Dialog, DialogActions, DialogContent, DialogTitle, Tab, Tabs, TextField, Typography } from '@mui/material';
import { endTrip, getPage, startTrip } from '../../api/client';
import { useApiResource, resourceState } from '../../api/useApiResource';
import type { ConnectionState } from '../../realtime/RealtimeProvider';
import { useRealtime } from '../../realtime/RealtimeProvider';
import type { CursorPage, RoutePoint, TripEvent, TripRoute, TripSummary, VideoSegment } from '../../api/contracts';
import { cleanStatus, DataStateNotice, EmptyState, formatBytes, formatDateTime, formatDuration, formatLocalTime, PageHeading, Panel, StatusPill } from '../../components/shared';

type TripTab = 'overview' | 'route' | 'events' | 'video';

export function TripsPage({ connection, onTripStarted }: { connection: ConnectionState; onTripStarted: () => void }) {
  const drivers = useApiResource<{short_id:string}[]>('drivers','drivers');
  const [driverId,setDriverId] = useState('');
  const currentResource = useApiResource<TripSummary | null>('current-trip', 'trips/current', 'current-trip');
  const historyResource = useApiResource<CursorPage<TripSummary>>('trip-history', 'trips?limit=50');
  const { messages } = useRealtime();
  const [historyOlder, setHistoryOlder] = useState<TripSummary[]>([]);
  const [historyCursor, setHistoryCursor] = useState<string | null>(null);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [tripAction, setTripAction] = useState<'start' | 'end' | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [endDialogOpen, setEndDialogOpen] = useState(false);
  const [endRequestId, setEndRequestId] = useState('');
  const lastTripSignature = useRef('');

  useEffect(() => { if (historyResource.data) setHistoryCursor(historyResource.data.next_cursor); }, [historyResource.data]);
  useEffect(() => {
    const latest = [...messages].reverse().find((message) => message.type === 'trip.changed');
    if (!latest) return;
    const trip = latest.data as TripSummary | null;
    const signature = trip ? `${trip.trip_uuid}:${trip.status}:${trip.revision}` : 'none';
    if (signature === lastTripSignature.current) return;
    lastTripSignature.current = signature;
    void currentResource.refresh();
    void historyResource.refresh();
  }, [messages, currentResource.refresh, historyResource.refresh]);

  const currentTrip = currentResource.data && currentResource.data.status !== 'completed' ? currentResource.data : null;
  const history = useMemo(() => {
    const byId = new Map<string, TripSummary>();
    for (const trip of [...(historyResource.data?.items ?? []), ...historyOlder]) byId.set(trip.trip_uuid, trip);
    if (currentTrip) byId.set(currentTrip.trip_uuid, currentTrip);
    return [...byId.values()].sort((a, b) => Date.parse(b.start_time) - Date.parse(a.start_time));
  }, [historyResource.data, historyOlder, currentTrip]);

  useEffect(() => {
    if (!selectedId && (currentTrip?.trip_uuid || history[0]?.trip_uuid)) setSelectedId(currentTrip?.trip_uuid ?? history[0].trip_uuid);
  }, [selectedId, currentTrip?.trip_uuid, history]);

  const selected = history.find((trip) => trip.trip_uuid === selectedId) ?? (selectedId === currentTrip?.trip_uuid ? currentTrip : null);
  const canStart = currentResource.data === null && !currentResource.loading && !currentResource.error;
  const canEnd = currentTrip?.status === 'active';

  const loadHistory = async () => {
    if (!historyCursor || loadingHistory) return;
    setLoadingHistory(true);
    try {
      const page = await getPage<TripSummary>('trips', historyCursor);
      setHistoryOlder((items) => [...items, ...page.items]);
      setHistoryCursor(page.next_cursor);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : 'Could not load older trips.');
    } finally { setLoadingHistory(false); }
  };

  const beginTrip = async () => {
    setTripAction('start'); setActionError(null);
    try {
      await startTrip(driverId || undefined);
      onTripStarted();
    } catch (error) {
      setActionError(error instanceof Error ? error.message : 'Could not start the trip.');
      await currentResource.refresh();
    } finally { setTripAction(null); }
  };

  const requestEnd = () => { setEndRequestId(crypto.randomUUID()); setEndDialogOpen(true); setActionError(null); };
  const confirmEnd = async () => {
    if (!currentTrip?.trip_uuid || !endRequestId) return;
    setTripAction('end'); setActionError(null);
    try {
      const ended = await endTrip(currentTrip.trip_uuid, endRequestId);
      setSelectedId(ended.trip_uuid);
      setEndDialogOpen(false);
      await Promise.all([currentResource.refresh(), historyResource.refresh()]);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : 'The trip end result is uncertain. Refreshing from the Edge API.');
      await currentResource.refresh();
      await historyResource.refresh();
    } finally { setTripAction(null); }
  };

  const action = currentResource.loading && currentResource.data === undefined
    ? <Button variant="outlined" disabled>Checking trip…</Button>
    : canStart
    ? <Button variant="contained" onClick={() => void beginTrip()} disabled={tripAction !== null}> {tripAction === 'start' ? 'Starting…' : 'Start trip'} </Button>
    : canEnd
      ? <Button variant="contained" color="error" onClick={requestEnd} disabled={tripAction !== null}>End current trip</Button>
      : <StatusPill label={currentTrip ? cleanStatus(currentTrip.status) : 'No active trip'} status={currentTrip?.status ?? 'idle'} />;

  return <section className="trips-page page-layout" aria-label="Trips">
    <PageHeading eyebrow="TRIP MANAGEMENT" title="Trips & history" subtitle="Review one trip at a time. Controls apply only to the current trip." action={action} />
    {canStart && <Autocomplete className="trip-driver-picker" size="small" disableClearable
      options={['',...(drivers.data || []).map((driver) => driver.short_id)]} value={driverId}
      getOptionLabel={(option) => option || 'Configured driver'} onChange={(_,value) => setDriverId(value)}
      renderInput={(params) => <TextField {...params} label="Driver for this trip" placeholder="Search drivers" />} />}
    {actionError && <Alert severity="error" className="trip-action-error" onClose={() => setActionError(null)}>{actionError}</Alert>}
    {currentResource.error && <DataStateNotice state={resourceState(currentResource, connection)} error={currentResource.error.message} compact onRetry={() => void currentResource.refresh()} />}
    {connection !== 'connected' && <DataStateNotice state="stale" compact />}
    <div className="trips-layout">
      <TripDetail key={selected?.trip_uuid ?? 'none'} trip={selected} currentTrip={currentTrip} connection={connection} />
      <Panel title="Trip history" eyebrow="NEWEST FIRST" trailing={<span className="log-count">{history.length} trips</span>} className="history-panel">
        <div className="history-scroll" aria-label="Trip history list">
          {history.length ? history.map((trip) => <button type="button" key={trip.trip_uuid} onClick={() => setSelectedId(trip.trip_uuid)} className={`history-item ${selectedId === trip.trip_uuid ? 'selected' : ''}`} aria-pressed={selectedId === trip.trip_uuid}>
            <div className="history-item-top"><strong>Trip {trip.trip_uuid.slice(0, 8).toUpperCase()}</strong><StatusPill label={cleanStatus(trip.status)} status={trip.status} /></div>
            <span className="history-time">{formatDateTime(trip.start_time)}</span>
            <div className="history-item-bottom"><span>{formatDuration(trip.duration_seconds)}</span><span>{trip.distance_km.toFixed(1)} km</span></div>
          </button>) : historyResource.loading ? <DataStateNotice state="loading" compact />
            : historyResource.error ? <DataStateNotice state={resourceState(historyResource, connection)} error={historyResource.error.message} compact onRetry={() => void historyResource.refresh()} />
              : <EmptyState title="No trips recorded" detail="Start a trip when the vehicle is parked and ready." />}
        </div>
        <div className="history-footer">
          {historyCursor ? <Button variant="text" onClick={() => void loadHistory()} disabled={loadingHistory}>{loadingHistory ? 'Loading…' : 'Load older trips'}</Button> : <Typography>End of trip history</Typography>}
        </div>
      </Panel>
    </div>
    <div className="stationary-hint"><span aria-hidden="true">ⓘ</span> Use trip controls and review detailed records only when parked.</div>
    <Dialog open={endDialogOpen} onClose={() => tripAction === null && setEndDialogOpen(false)} maxWidth="xs" fullWidth>
      <DialogTitle>End the current trip?</DialogTitle>
      <DialogContent><Typography className="dialog-copy">This ends trip <strong>{currentTrip?.trip_uuid.slice(0, 8).toUpperCase()}</strong>. The selected history item does not change which trip is ended.</Typography></DialogContent>
      <DialogActions><Button onClick={() => setEndDialogOpen(false)} disabled={tripAction !== null}>Cancel</Button><Button color="error" variant="contained" onClick={() => void confirmEnd()} disabled={tripAction !== null}>{tripAction === 'end' ? 'Ending…' : 'End current trip'}</Button></DialogActions>
    </Dialog>
  </section>;
}

function TripDetail({ trip, currentTrip, connection }: { trip: TripSummary | null; currentTrip: TripSummary | null; connection: ConnectionState }) {
  const [tab, setTab] = useState<TripTab>('overview');
  const { messages } = useRealtime();
  const detail = useApiResource<TripSummary>(`trip-detail-${trip?.trip_uuid ?? 'none'}`, trip ? `trips/${encodeURIComponent(trip.trip_uuid)}` : 'trips/current');
  const route = useApiResource<TripRoute>(`trip-route-${trip?.trip_uuid ?? 'none'}`, trip ? `trips/${encodeURIComponent(trip.trip_uuid)}/route` : 'trips/current');
  const events = useApiResource<CursorPage<TripEvent>>(`trip-events-${trip?.trip_uuid ?? 'none'}`, trip ? `trips/${encodeURIComponent(trip.trip_uuid)}/events?limit=50` : 'trips/current');
  const videos = useApiResource<{ segments: VideoSegment[] }>(`trip-videos-${trip?.trip_uuid ?? 'none'}`, trip ? `trips/${encodeURIComponent(trip.trip_uuid)}/videos` : 'trips/current');
  const [olderEvents, setOlderEvents] = useState<TripEvent[]>([]);
  const [eventCursor, setEventCursor] = useState<string | null>(null);
  const [eventLoading, setEventLoading] = useState(false);
  const [eventError, setEventError] = useState<string | null>(null);
  const [videoSegmentId, setVideoSegmentId] = useState<string | null>(null);
  const [seekEvent, setSeekEvent] = useState<TripEvent | null>(null);
  const lastChange = useRef('');
  const lastEventSequence = useRef(0);

  useEffect(() => { setEventCursor(events.data?.next_cursor ?? null); }, [events.data]);
  useEffect(() => {
    if (!trip) return;
    const current = [...messages].reverse().find((message) => message.type === 'trip.changed');
    const summary = current?.data as TripSummary | null | undefined;
    const signature = summary ? `${summary.trip_uuid}:${summary.status}:${summary.revision}` : '';
    if (summary?.trip_uuid === trip.trip_uuid && signature !== lastChange.current) { lastChange.current = signature; void detail.refresh(); }
    const newEvent = messages.some((message) => {
      if (message.seq <= lastEventSequence.current || message.type !== 'ai.event') return false;
      const belongs = (message.data as { trip_uuid?: string }).trip_uuid === trip.trip_uuid;
      lastEventSequence.current = Math.max(lastEventSequence.current, message.seq);
      return belongs;
    });
    if (newEvent) void events.refresh();
  }, [messages, trip, detail.refresh, events.refresh]);

  const selected = trip ? currentTrip?.trip_uuid === trip.trip_uuid ? currentTrip : detail.data ?? trip : null;
  const eventRows = useMemo(() => {
    const byId = new Map<string, TripEvent>();
    for (const event of [...(events.data?.items ?? []), ...olderEvents]) byId.set(event.event_id, event);
    return [...byId.values()].sort((a, b) => Date.parse(b.ts) - Date.parse(a.ts));
  }, [events.data, olderEvents]);

  const loadEvents = async () => {
    if (!trip || !eventCursor || eventLoading) return;
    setEventLoading(true);
    setEventError(null);
    try { const page = await getPage<TripEvent>(`trips/${encodeURIComponent(trip.trip_uuid)}/events`, eventCursor); setOlderEvents((current) => [...current, ...page.items]); setEventCursor(page.next_cursor); }
    catch (error) { setEventError(error instanceof Error ? error.message : 'Could not load older events.'); }
    finally { setEventLoading(false); }
  };

  if (!trip) return <Panel title="Selected trip" eyebrow="DETAILS" className="trip-detail-panel"><EmptyState title="Select a trip" detail="Choose a trip from history to view its summary, route, events and video." /></Panel>;
  const isCurrent = currentTrip?.trip_uuid === trip.trip_uuid;
  return <Panel title={`Trip ${trip.trip_uuid.slice(0, 8).toUpperCase()}`} eyebrow={isCurrent ? 'CURRENT TRIP' : 'SELECTED TRIP'} trailing={<StatusPill label={cleanStatus(selected?.status)} status={selected?.status} />} className="trip-detail-panel">
    <div className="trip-detail-summary">
      <div><small>STARTED</small><strong>{formatDateTime(selected?.start_time)}</strong></div>
      <div><small>DURATION</small><strong>{formatDuration(selected?.duration_seconds)}</strong></div>
      <div><small>DISTANCE</small><strong>{selected?.distance_km?.toFixed(1) ?? '—'} km</strong></div>
      <div><small>AVERAGE SPEED</small><strong>{selected?.avg_speed_kmh != null ? `${selected.avg_speed_kmh.toFixed(0)} km/h` : '—'}</strong></div>
      <div><small>EVENTS</small><strong>{selected?.event_count ?? '—'}</strong></div>
    </div>
    <Tabs value={tab} onChange={(_, value: TripTab) => setTab(value)} variant="scrollable" scrollButtons="auto" className="trip-tabs" aria-label="Trip details">
      <Tab value="overview" label="Overview" /><Tab value="route" label="Route" /><Tab value="events" label={`Events${selected?.event_count ? ` (${selected.event_count})` : ''}`} /><Tab value="video" label="Video" />
    </Tabs>
    <div className="trip-tab-body">
      {tab === 'overview' && <Overview trip={selected} isCurrent={isCurrent} error={detail.error?.message} onRetry={() => void detail.refresh()} />}
      {tab === 'route' && <RouteTab route={route.data} loading={route.loading} error={route.error?.message} onRetry={() => void route.refresh()} />}
      {tab === 'events' && <EventsTab rows={eventRows} loading={events.loading} error={events.error?.message} onRetry={() => void events.refresh()} cursor={eventCursor} loadOlder={() => void loadEvents()} loadingOlder={eventLoading} paginationError={eventError} onOpenVideo={(event) => { setVideoSegmentId(event.segment_id); setSeekEvent(event.segment_id ? event : null); setTab('video'); }} />}
      {tab === 'video' && <VideoTab segments={videos.data?.segments ?? []} loading={videos.loading} error={videos.error?.message} onRetry={() => void videos.refresh()} selectedSegmentId={videoSegmentId} seekEvent={seekEvent} onSegmentChange={(id) => { setVideoSegmentId(id); setSeekEvent(null); }} />}
    </div>
    {connection !== 'connected' && <div className="trip-stale-caption">Trip details may be stale while the local live connection is interrupted.</div>}
  </Panel>;
}

function Overview({ trip, isCurrent, error, onRetry }: { trip: TripSummary | null; isCurrent: boolean; error?: string; onRetry: () => void }) {
  if (!trip) return error ? <DataStateNotice state="error" error={error} compact onRetry={onRetry} /> : <EmptyState title="Trip details unavailable" detail="Could not load this trip from the local Edge API." />;
  return <div className="trip-overview">
    {error && <DataStateNotice state="stale" error={error} compact />}
    <div className="trip-overview-banner"><span className="overview-symbol">⌁</span><div><strong>{isCurrent && trip.status === 'active' ? 'Trip in progress' : cleanStatus(trip.status)}</strong><span>{formatDateTime(trip.start_time)}{trip.end_time ? ` — ${formatDateTime(trip.end_time)}` : ' — end time pending'}</span></div></div>
    <div className="trip-meta-grid"><div><small>DRIVER</small><strong>{trip.driver_id || '—'}</strong></div><div><small>TELEMETRY SOURCE</small><strong>{cleanStatus(trip.source)}</strong></div><div><small>ORIGIN</small><strong>{cleanStatus(trip.origin)}</strong></div><div><small>TRIP ID</small><strong title={trip.trip_uuid}>{trip.trip_uuid.slice(0, 16)}…</strong></div></div>
    {trip.source === 'simulator' && <div className="simulation-note">Simulator telemetry · not physical vehicle data</div>}
  </div>;
}

function RouteTab({ route, loading, error, onRetry }: { route?: TripRoute; loading: boolean; error?: string; onRetry: () => void }) {
  if (loading && !route) return <DataStateNotice state="loading" compact />;
  if (error && !route) return <DataStateNotice state="error" error={error} compact onRetry={onRetry} />;
  if (!route?.points.length) return <EmptyState title="No route recorded" detail="This trip has no valid GPS coordinates to draw." />;
  return <RouteCanvas points={route.points} markers={route.event_markers} truncated={route.truncated} />;
}

function RouteCanvas({ points, markers, truncated }: { points: RoutePoint[]; markers: TripRoute['event_markers']; truncated: boolean }) {
  const [zoom, setZoom] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number; offsetX: number; offsetY: number } | null>(null);
  const positions = useMemo(() => {
    const latitudes = points.map((point) => point.lat), longitudes = points.map((point) => point.lon);
    const minLat = Math.min(...latitudes), maxLat = Math.max(...latitudes), minLon = Math.min(...longitudes), maxLon = Math.max(...longitudes);
    const latSpan = maxLat - minLat || 0.0001, lonSpan = maxLon - minLon || 0.0001;
    const normalize = (point: { lat: number; lon: number }) => ({ x: 8 + ((point.lon - minLon) / lonSpan) * 84, y: 8 + ((maxLat - point.lat) / latSpan) * 84 });
    return { line: points.map((point) => { const p = normalize(point); return `${p.x.toFixed(2)},${p.y.toFixed(2)}`; }).join(' '), markers: markers.map((marker) => ({ ...marker, ...normalize(marker) })), start: normalize(points[0]), end: normalize(points[points.length - 1]) };
  }, [points, markers]);
  const onPointerMove = (event: React.PointerEvent<SVGSVGElement>) => {
    if (!drag.current) return;
    const rect = event.currentTarget.getBoundingClientRect();
    setOffset({ x: drag.current.offsetX + (event.clientX - drag.current.x) * 100 / rect.width, y: drag.current.offsetY + (event.clientY - drag.current.y) * 100 / rect.height });
  };
  return <div className="route-wrap">
    <div className="route-toolbar"><span>{points.length} GPS points{truncated ? ' · simplified for display' : ''}</span><div><Button size="small" onClick={() => setZoom((value) => Math.min(3, value + 0.25))} aria-label="Zoom in">+</Button><Button size="small" onClick={() => setZoom((value) => Math.max(0.75, value - 0.25))} aria-label="Zoom out">−</Button><Button size="small" onClick={() => { setZoom(1); setOffset({ x: 0, y: 0 }); }}>Fit route</Button></div></div>
    <svg className="route-svg" viewBox="0 0 100 100" role="img" aria-label={`GPS route with ${points.length} points`} onPointerDown={(event) => { drag.current = { x: event.clientX, y: event.clientY, offsetX: offset.x, offsetY: offset.y }; event.currentTarget.setPointerCapture(event.pointerId); }} onPointerMove={onPointerMove} onPointerUp={() => { drag.current = null; }} onPointerCancel={() => { drag.current = null; }}>
      <g transform={`translate(${offset.x} ${offset.y}) translate(50 50) scale(${zoom}) translate(-50 -50)`}>
        <polyline points={positions.line} fill="none" stroke="#A02121" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
        <circle cx={positions.start.x} cy={positions.start.y} r="2.8" className="route-start" vectorEffect="non-scaling-stroke" />
        <circle cx={positions.end.x} cy={positions.end.y} r="2.8" className="route-end" vectorEffect="non-scaling-stroke" />
        {positions.markers.map((marker) => <circle key={marker.event_id} cx={marker.x} cy={marker.y} r="2.3" className="route-event-marker" vectorEffect="non-scaling-stroke"><title>{marker.subparam} · severity {marker.severity}</title></circle>)}
      </g>
    </svg>
    <div className="route-legend"><span><i className="legend-start" />Start</span><span><i className="legend-end" />End</span><span><i className="legend-event" />Event</span><span className="route-neutral-note">GPS path on a neutral local canvas · no map tiles</span></div>
  </div>;
}

function EventsTab({ rows, loading, error, onRetry, cursor, loadOlder, loadingOlder, paginationError, onOpenVideo }: { rows: TripEvent[]; loading: boolean; error?: string; onRetry: () => void; cursor: string | null; loadOlder: () => void; loadingOlder: boolean; paginationError: string | null; onOpenVideo: (event: TripEvent) => void }) {
  if (loading && !rows.length) return <DataStateNotice state="loading" compact />;
  if (error && !rows.length) return <DataStateNotice state="error" error={error} compact onRetry={onRetry} />;
  if (!rows.length) return <EmptyState title="No trip events" detail="Events recorded during this trip will appear here." />;
  return <div className="trip-events-body">{paginationError && <DataStateNotice state="error" error={paginationError} compact onRetry={loadOlder} />}<div className="trip-event-list">{rows.map((event) => <article className="trip-event-item" key={event.event_id}>
    <span className={`severity-mark severity-${event.severity}`} aria-label={`Severity ${event.severity}`} />
    <div className="trip-event-copy"><div><strong>{cleanStatus(event.detail || event.type)}</strong><span className="event-severity">Severity {event.severity}</span></div><small>{formatDateTime(event.ts)} · {formatDuration(event.duration_seconds)} · {cleanStatus(event.source)}</small></div>
    {event.segment_id ? <Button size="small" onClick={() => onOpenVideo(event)} className="event-video-link">View clip</Button> : <span className="event-video-missing">No retained clip</span>}
  </article>)}</div>{cursor && <Button variant="text" onClick={loadOlder} disabled={loadingOlder}>{loadingOlder ? 'Loading…' : 'Load older events'}</Button>}</div>;
}

function VideoTab({ segments, loading, error, onRetry, selectedSegmentId, seekEvent, onSegmentChange }: { segments: VideoSegment[]; loading: boolean; error?: string; onRetry: () => void; selectedSegmentId: string | null; seekEvent: TripEvent | null; onSegmentChange: (id: string) => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const segment = selectedSegmentId ? segments.find((item) => item.segment_id === selectedSegmentId) : segments.find((item) => item.availability === 'available') ?? segments[0];
  useEffect(() => {
    if (!seekEvent || !segment || segment.availability !== 'available' || !video.current) return;
    const seek = () => {
      const offset = Math.max(0, (Date.parse(seekEvent.ts) - Date.parse(segment.start_time)) / 1000);
      video.current!.currentTime = Number.isFinite(video.current!.duration) ? Math.min(video.current!.duration, offset) : offset;
    };
    if (video.current.readyState >= 1) seek();
    else video.current.addEventListener('loadedmetadata', seek, { once: true });
    return () => video.current?.removeEventListener('loadedmetadata', seek);
  }, [seekEvent?.event_id, segment?.segment_id, segment?.availability, segment?.start_time]);
  if (loading && !segments.length) return <DataStateNotice state="loading" compact />;
  if (error && !segments.length) return <DataStateNotice state="error" error={error} compact onRetry={onRetry} />;
  if (!segments.length) return <EmptyState title="No video segments" detail="The Edge API has no retained video for this trip." />;
  if (selectedSegmentId && !segment) return <EmptyState title="Video segment unavailable" detail="The event references a segment that is no longer in the local manifest." />;
  return <div className="video-tab">
    {segment?.availability === 'available' && segment.playback_url ? <video key={segment.segment_id} ref={video} controls preload="metadata" src={segment.playback_url} aria-label="Trip video segment" />
      : <EmptyState title={segment?.availability === 'expired' ? 'Video expired' : 'Video unavailable'} detail={segment?.availability === 'expired' ? 'This segment is no longer retained on the Edge device.' : 'This segment is not finalized or cannot be read.'} />}
    <div className="video-segment-row"><label htmlFor="video-segment">Segment</label><select id="video-segment" value={segment?.segment_id ?? ''} onChange={(event) => onSegmentChange(event.target.value)}>{segments.map((item) => <option value={item.segment_id} key={item.segment_id}>{formatLocalTime(item.start_time)} · {formatBytes(item.size_bytes)} · {cleanStatus(item.availability)}</option>)}</select></div>
    {seekEvent && segment && <Typography className="video-event-caption">Seeking to {formatLocalTime(seekEvent.ts)} · {cleanStatus(seekEvent.detail || seekEvent.type)}</Typography>}
  </div>;
}
