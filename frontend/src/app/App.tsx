import { useEffect, useState } from 'react';
import { CssBaseline, ThemeProvider } from '@mui/material';
import type { DashboardSnapshot } from '../api/contracts';
import { useApiResource } from '../api/useApiResource';
import { AppShell, type AppRoute } from '../layouts/AppShell';
import { RealtimeProvider, useRealtime } from '../realtime/RealtimeProvider';
import { theme } from './theme';
import { DashboardPage } from '../features/dashboard/DashboardPage';
import { AIPage } from '../features/ai/AIPage';
import { TripsPage } from '../features/trips/TripsPage';
import { SyncPage } from '../features/sync/SyncPage';

function normalizePath(path: string): AppRoute { return path === '/ai' || path === '/trips' || path === '/sync' ? path : '/'; }

function RoutedApp() {
  const [path, setPath] = useState<AppRoute>(() => normalizePath(window.location.pathname));
  const dashboard = useApiResource<DashboardSnapshot>('dashboard', 'dashboard', 'dashboard');
  const { connection, alert } = useRealtime();

  useEffect(() => {
    const onPopState = () => setPath(normalizePath(window.location.pathname));
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const navigate = (next: AppRoute) => {
    if (next === path) return;
    window.history.pushState({}, '', next);
    setPath(next);
  };

  return <ThemeProvider theme={theme}><CssBaseline /><AppShell path={path} onNavigate={navigate} connection={connection} dashboard={dashboard.data} alert={alert}>
    {path === '/' && <DashboardPage resource={dashboard} connection={connection} />}
    {(path === '/ai' || dashboard.data?.trip_status === 'active') &&
      <div style={{ display: path === '/ai' ? 'contents' : 'none' }}><AIPage connection={connection} /></div>}
    {path === '/trips' && <TripsPage connection={connection} onTripStarted={() => navigate('/ai')} />}
    {path === '/sync' && <SyncPage connection={connection} />}
  </AppShell></ThemeProvider>;
}

export default function App() { return <RealtimeProvider><RoutedApp /></RealtimeProvider>; }
