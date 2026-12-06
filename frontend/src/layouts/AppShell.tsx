import { useEffect, useState, type PropsWithChildren } from 'react';
import { Button, Dialog, DialogActions, DialogContent, DialogTitle, Typography } from '@mui/material';
import type { DashboardSnapshot, DriverStatus } from '../api/contracts';
import type { ConnectionState, DriverAlert } from '../realtime/RealtimeProvider';
import { cleanStatus, DriverAlertBanner, StatusPill } from '../components/shared';

export type AppRoute = '/' | '/ai' | '/trips' | '/sync';
export const routeNames: Record<AppRoute, string> = { '/': 'Dashboard', '/ai': 'AI Monitor', '/trips': 'Trips', '/sync': 'Synchronization' };

const navItems: { path: AppRoute; label: string; icon: string }[] = [
  { path: '/', label: 'Dashboard', icon: '◫' },
  { path: '/ai', label: 'AI Monitor', icon: '◉' },
  { path: '/trips', label: 'Trips', icon: '⌁' },
  { path: '/sync', label: 'Sync', icon: '⇄' },
];

function Clock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => { const timer = window.setInterval(() => setNow(new Date()), 15000); return () => window.clearInterval(timer); }, []);
  return <span className="header-clock"><span>{new Intl.DateTimeFormat(undefined, { hour: '2-digit', minute: '2-digit' }).format(now)}</span><small>{new Intl.DateTimeFormat(undefined, { weekday: 'short', month: 'short', day: 'numeric' }).format(now)}</small></span>;
}

function FatigueAlert({ score, simulated, connected }: { score: number; simulated: boolean; connected: boolean }) {
  const [acknowledged, setAcknowledged] = useState(false);
  return <Dialog open={connected && !acknowledged} role="alertdialog" aria-labelledby="fatigue-alert-title" aria-describedby="fatigue-alert-message">
    <DialogTitle id="fatigue-alert-title">{simulated ? 'Simulated high fatigue risk' : 'High fatigue risk'}</DialogTitle>
    <DialogContent id="fatigue-alert-message">Edge fatigue risk is {score.toFixed(0)} / 100. Pull over when it is safe and take a break.</DialogContent>
    <DialogActions><Button variant="contained" onClick={() => setAcknowledged(true)}>Acknowledge</Button></DialogActions>
  </Dialog>;
}

export function AppShell({ children, path, onNavigate, connection, dashboard, alert }: PropsWithChildren<{
  path: AppRoute;
  onNavigate: (path: AppRoute) => void;
  connection: ConnectionState;
  dashboard?: DashboardSnapshot;
  alert: DriverAlert | null;
}>) {
  const driverStatus = (alert?.driver_status ?? dashboard?.driver_status ?? 'unknown') as DriverStatus;
  const warning = alert?.action !== 'clear' && ['warning', 'dangerous'].includes(driverStatus);
  const connectionLabel = connection === 'connected' ? 'Edge connected' : connection === 'connecting' ? 'Connecting' : 'Reconnecting';
  return <div className="app-shell">
    {dashboard?.trip_status === 'active' && dashboard.fatigue_risk_level === 'high' && dashboard.fatigue_risk_score != null &&
      <FatigueAlert key={`${dashboard.trip_uuid}-${dashboard.fatigue_risk_source}`} score={dashboard.fatigue_risk_score}
        simulated={dashboard.fatigue_risk_source === 'simulator'} connected={connection === 'connected'} />}
    <aside className="sidebar" aria-label="Main navigation">
      <div className="brand-mark"><span className="brand-symbol">A</span><span className="brand-name">AiDAS<strong>Edge</strong></span></div>
      <nav className="main-nav">
        {navItems.map((item) => <Button key={item.path} className={`nav-item ${path === item.path ? 'selected' : ''}`} onClick={() => onNavigate(item.path)} aria-current={path === item.path ? 'page' : undefined}>
          <span className="nav-icon" aria-hidden="true">{item.icon}</span><span className="nav-label">{item.label}</span>
        </Button>)}
      </nav>
      <div className="sidebar-footer"><span className="edge-indicator" /><span>LOCAL EDGE</span><small>Alpha</small></div>
    </aside>
    <div className="app-main">
      <header className="topbar">
        <div className="topbar-title"><Typography className="topbar-kicker">AiDAS EDGE / ALPHA</Typography><Typography component="h1">{routeNames[path]}</Typography></div>
        <div className="topbar-meta">
          {warning ? <StatusPill label={cleanStatus(driverStatus)} status={driverStatus} className="header-driver-status" /> : null}
          <div className="driver-identity"><small>DRIVER</small><strong>{dashboard?.driver_id || '—'}</strong></div>
          <StatusPill label={connectionLabel} status={connection} />
          <Clock />
        </div>
      </header>
      <main className={`main-content ${warning ? 'has-driver-alert' : ''}`}>
        {warning && <DriverAlertBanner status={driverStatus} message={alert?.message || 'Driver state requires attention.'} />}
        <div className="page-frame">{children}</div>
      </main>
    </div>
  </div>;
}
