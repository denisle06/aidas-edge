import React from 'react';
import { createRoot } from 'react-dom/client';
import { CssBaseline, ThemeProvider, createTheme } from '@mui/material';

createRoot(document.getElementById('root')!).render(
  <React.StrictMode><ThemeProvider theme={createTheme()}><CssBaseline /></ThemeProvider></React.StrictMode>,
);
