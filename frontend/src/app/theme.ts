import { createTheme } from '@mui/material/styles';

export const theme = createTheme({
  palette: {
    mode: 'light',
    primary: { main: '#A02121', dark: '#7B1717' },
    secondary: { main: '#303F87' },
    background: { default: '#F2F3F5', paper: '#FFFFFF' },
    text: { primary: '#20242B', secondary: '#5E6673' },
    success: { main: '#287C4B' },
    warning: { main: '#9A5B00' },
    error: { main: '#B42318' },
  },
  typography: { fontFamily: 'Roboto, Arial, sans-serif', button: { textTransform: 'none', fontWeight: 700 } },
  shape: { borderRadius: 8 },
  components: {
    MuiButton: { styleOverrides: { root: { minHeight: 44, borderRadius: 7 } } },
    MuiIconButton: { styleOverrides: { root: { minWidth: 44, minHeight: 44 } } },
    MuiPaper: { styleOverrides: { rounded: { borderRadius: 9 } } },
  },
});
