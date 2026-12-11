/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        graphite: {
          900: '#202321',
          800: '#292D2A',
          700: '#353A36',
          600: '#49504B',
        },
        ivory: {
          50: '#FAF9F5',
          100: '#F2F0E9',
          200: '#EAE7DD',
        },
        stone: {
          200: '#E6E3DA',
          300: '#D8D5CC',
          400: '#C3BFB3',
        },
        muted: {
          400: '#929893',
          500: '#777D78',
          600: '#5C625D',
        },
        copper: {
          50: '#F6EEE7',
          100: '#ECDACA',
          500: '#B8794B',
          600: '#9E643B',
          700: '#82502E',
        },
        semantic: {
          realText: '#2A5E43',
          realBg: '#EBF3EE',
          realBorder: '#C5DBC9',
          fakeText: '#8E3535',
          fakeBg: '#F8ECEC',
          fakeBorder: '#E3C2C2',
          inconclusiveText: '#875B20',
          inconclusiveBg: '#F7EFE0',
          inconclusiveBorder: '#E2CEAA',
          infoText: '#3A5064',
          infoBg: '#ECF1F5',
          infoBorder: '#C9D6E0',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      boxShadow: {
        subtle: '0 1px 2px 0 rgba(32, 35, 33, 0.05)',
        panel: '0 1px 3px 0 rgba(32, 35, 33, 0.06), 0 1px 2px -1px rgba(32, 35, 33, 0.04)',
      },
    },
  },
  plugins: [],
};
