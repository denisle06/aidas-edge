import type { PropsWithChildren, ReactNode } from 'react';
import { Alert, Box, Button, Chip, CircularProgress, Paper, Typography } from '@mui/material';
import type { DataState } from '../api/contracts';

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '—';
  const whole = Math.floor(seconds);
  const hours = Math.floor(whole / 3600);
  return `${String(hours).padStart(2, '0')}:${String(Math.floor((whole % 3600) / 60)).padStart(2, '0')}:${String(whole % 60).padStart(2, '0')}`;
}

export function formatLocalTime(value: string | null | undefined, options?: Intl.DateTimeFormatOptions): string {
  if (!value) return '—';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? '—' : new Intl.DateTimeFormat(undefined, options ?? { hour: '2-digit', minute: '2-digit' }).format(date);
}

export function formatDateTime(value: string | null | undefined): string {
  return formatLocalTime(value, { month: 'short', day: '2-digit', hour: '2-digit', minute: '2-digit' });
}

export function formatBytes(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value) || value < 0) return 'N/A';
  if (value === 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  const index = Math.min(units.length - 1, Math.floor(Math.log(value) / Math.log(1024)));
  return `${(value / 1024 ** index).toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

export function formatRate(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value) || value < 0) return 'N/A';
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)} Mbps`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(0)} kbps`;
  return `${value.toFixed(0)} bps`;
}

export function cleanStatus(value: string | null | undefined): string {
  if (!value) return 'Unknown';
  return value.replace(/_/g, ' ').replace(/\b\w/g, (letter: string) => letter.toUpperCase());
}

export function StatusPill({ label, status = 'unknown', className = '' }: { label: string; status?: string; className?: string }) {
  const normalized = status.toLowerCase();
  const tone = ['active', 'available', 'connected', 'complete', 'completed', 'attentive', 'up_to_date'].includes(normalized)
    ? 'positive'
    : ['warning', 'pending', 'uploading', 'retry_waiting', 'simulated', 'reconnecting', 'stale'].includes(normalized)
      ? 'caution'
      : ['dangerous', 'failed', 'offline', 'unavailable', 'error', 'missing'].includes(normalized)
        ? 'negative' : 'neutral';
  return <span className={`status-pill ${tone} ${className}`}><span className="status-dot" />{label}</span>;
}

export function PageHeading({ eyebrow, title, subtitle, action }: { eyebrow: string; title: string; subtitle?: string; action?: ReactNode }) {
  return <div className="page-heading">
    <div className="page-heading-copy"><Typography className="eyebrow">{eyebrow}</Typography><Typography component="h1" className="page-title">{title}</Typography>{subtitle && <Typography className="page-subtitle">{subtitle}</Typography>}</div>
    {action && <div className="page-heading-action">{action}</div>}
  </div>;
}

export function Panel({ title, eyebrow, trailing, children, className = '' }: PropsWithChildren<{ title: string; eyebrow?: string; trailing?: ReactNode; className?: string }>) {
  return <Paper elevation={0} className={`panel ${className}`}>
    <div className="panel-heading">
      <div>{eyebrow && <Typography className="eyebrow">{eyebrow}</Typography>}<Typography component="h2" className="panel-title">{title}</Typography></div>
      {trailing}
    </div>
    {children}
  </Paper>;
}

export function MetricCard({ label, value, unit, note, accent = 'red', icon }: { label: string; value: string; unit?: string; note?: string; accent?: 'red' | 'indigo' | 'green' | 'amber'; icon: string }) {
  return <Paper elevation={0} className={`metric-card ${accent}`}>
    <div className="metric-card-top"><Typography className="metric-label">{label}</Typography><span className="metric-icon" aria-hidden="true">{icon}</span></div>
    <div className="metric-value-line"><Typography component="p" className="metric-value">{value}</Typography>{unit && <Typography className="metric-unit">{unit}</Typography>}</div>
    {note && <Typography className="metric-note">{note}</Typography>}
  </Paper>;
}

const stateCopy: Record<DataState, { title: string; body: string }> = {
  loading: { title: 'Loading data', body: 'Connecting to the local Edge API.' },
  empty: { title: 'No data yet', body: 'There are no records to show for this selection.' },
  valid: { title: 'Live data', body: '' },
  stale: { title: 'Last known data', body: 'The local live connection is interrupted. Values may be out of date.' },
  unavailable: { title: 'Unavailable', body: 'This data is not available from the local Edge API.' },
  error: { title: 'Could not load data', body: 'The local Edge API returned an error.' },
  reconnecting: { title: 'Reconnecting', body: 'Waiting for the local live connection to recover.' },
};

export function DataStateNotice({ state, error, compact = false, onRetry }: { state: DataState; error?: string | null; compact?: boolean; onRetry?: () => void }) {
  const copy = stateCopy[state];
  if (state === 'valid') return null;
  if (state === 'loading') return <div className={`state-notice ${compact ? 'compact' : ''}`}><CircularProgress size={18} /><span>{copy.title}</span></div>;
  return <Alert severity={state === 'error' ? 'error' : state === 'stale' || state === 'reconnecting' ? 'warning' : 'info'} className={`state-notice ${compact ? 'compact' : ''}`}>
    <strong>{copy.title}</strong>{' '}{error || copy.body}{onRetry && <Button size="small" onClick={onRetry} className="state-retry">Retry</Button>}
  </Alert>;
}

export function EmptyState({ title, detail, action }: { title: string; detail: string; action?: ReactNode }) {
  return <div className="empty-state"><span className="empty-mark" aria-hidden="true">—</span><Typography component="h3">{title}</Typography><Typography>{detail}</Typography>{action}</div>;
}

export function LoadMore({ disabled, loading, onClick, label = 'Load older' }: { disabled?: boolean; loading?: boolean; onClick: () => void; label?: string }) {
  return <Button variant="text" size="small" disabled={disabled || loading} onClick={onClick} className="load-more">{loading ? 'Loading…' : label}</Button>;
}

export function DriverAlertBanner({ message, status }: { message: string; status: string }) {
  return <Box className={`driver-alert-banner ${status}`} role="status"><span aria-hidden="true">!</span><div><strong>{cleanStatus(status)} driver state</strong><small>{message}</small></div></Box>;
}

export function CompactChip({ label, color = 'default' }: { label: string; color?: 'default' | 'success' | 'warning' | 'error' }) {
  return <Chip size="small" label={label} color={color} />;
}
