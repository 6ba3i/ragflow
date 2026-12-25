import { inspectorServer } from '@react-dev-inspector/vite-plugin';
import react from '@vitejs/plugin-react';
import { execFileSync } from 'node:child_process';
import type { IncomingMessage } from 'node:http';
import path from 'path';
import { defineConfig, loadEnv } from 'vite';
import { createHtmlPlugin } from 'vite-plugin-html';
import { viteStaticCopy } from 'vite-plugin-static-copy';
import { appName } from './src/conf.json';

// Inject code location data attributes for react-dev-inspector
const inspectorBabelPlugin = (): import('vite').Plugin => ({
  name: 'inspector-babel',
  enforce: 'pre' as const,
  async transform(code: string, id: string) {
    if (id.includes('node_modules')) return;
    if (!/\.[jt]sx$/.test(id)) return;

    // Dynamically import babel transform to inject data attributes
    const { transform } = await import('@react-dev-inspector/babel-plugin');
    return {
      code: transform({
        filePath: id,
        sourceCode: code,
      }),
      map: null,
    };
  },
});

type MinifyValue = boolean | 'esbuild' | 'terser';

function resolveMinify(value: string | undefined): MinifyValue {
  if (value === undefined) return 'terser';
  const lower = value.toLowerCase();
  if (lower === 'false') return false;
  if (lower === 'esbuild') return 'esbuild';
  if (lower === 'terser') return 'terser';
  return 'terser';
}

async function isDesktopBackendRunning(): Promise<boolean> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 250);
  try {
    const response = await fetch('http://127.0.0.1:9380/api/v1/capabilities', {
      signal: controller.signal,
    });
    if (!response.ok) return false;
    const payload = (await response.json()) as {
      data?: { desktop?: boolean };
    };
    return Boolean(payload?.data?.desktop);
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

async function resolveDesktopTarget(
  mode: string,
  command: string,
  env: Record<string, string>,
): Promise<boolean> {
  const explicit = process.env.VITE_TARGET || env.VITE_TARGET || '';
  if (explicit === 'desktop') return true;
  if (explicit === 'server') return false;
  if (mode === 'desktop') return true;
  // In `vite` dev the target follows the running backend, so `npm run dev`
  // against bin/ragflow-desktop gets the desktop route table instead of the
  // server login/admin routes. Explicit VITE_TARGET or `npm run dev:desktop`
  // also works when the backend is started later.
  if (command === 'serve') return isDesktopBackendRunning();
  return false;
}

// https://vitejs.dev/config/
export default defineConfig(async ({ mode, command }) => {
  // Load env from .env file (also loads .env.local, .env.[mode], .env.[mode].local)
  const env = loadEnv(mode, process.cwd(), '');
  const desktopTarget = await resolveDesktopTarget(mode, command, env);
  let harnessRevision =
    process.env.VITE_HARNESS_REVISION || env.VITE_HARNESS_REVISION;
  if (mode === 'desktop' && !harnessRevision) {
    try {
      harnessRevision = execFileSync(
        'git',
        ['describe', '--always', '--dirty', '--abbrev=12'],
        {
          cwd: __dirname,
          encoding: 'utf8',
          stdio: ['ignore', 'pipe', 'ignore'],
        },
      ).trim();
    } catch {
      harnessRevision = 'unknown';
    }
  }

  // The frontend serves only the Go backend.
  const apiProxyTarget =
    process.env.VITE_API_PROXY_TARGET ||
    env.VITE_API_PROXY_TARGET ||
    'http://127.0.0.1:9380/';
  const adminProxyTarget =
    process.env.VITE_ADMIN_PROXY_TARGET ||
    env.VITE_ADMIN_PROXY_TARGET ||
    'http://127.0.0.1:9381/';
  const devPort = mode === 'desktop' && process.env.RAGFLOW_DEV_UI_PORT;
  // The desktop API trusts its loopback proxy. Check the browser before forwarding HTTP or WebSocket requests.
  function localDesktopOnly({
    headers,
    socket,
  }: IncomingMessage): false | undefined {
    const site = headers['sec-fetch-site'];
    if (
      socket.remoteAddress !== '127.0.0.1' ||
      (headers.host !== `127.0.0.1:${devPort}` &&
        headers.host !== `localhost:${devPort}`) ||
      (headers.origin && headers.origin !== `http://${headers.host}`) ||
      (site && site !== 'same-origin' && site !== 'none')
    )
      return false;
  }
  const proxyOptions = {
    changeOrigin: true,
    ws: true,
    bypass: devPort ? localDesktopOnly : undefined,
  };
  const proxy = {
    '/api/v1/admin': { ...proxyOptions, target: adminProxyTarget },
    '/api': { ...proxyOptions, target: apiProxyTarget },
    '/v1': { ...proxyOptions, target: apiProxyTarget },
  };

  return {
    plugins: [
      !devPort && inspectorBabelPlugin(),
      react(),
      viteStaticCopy({
        targets: [
          {
            src: 'src/conf.json',
            dest: './',
          },
          {
            src: 'node_modules/monaco-editor/min/vs/',
            dest: './',
          },
          {
            src: 'node_modules/pdfjs-dist/cmaps/',
            dest: 'pdfjs-dist/',
          },
          {
            src: 'node_modules/pdfjs-dist/standard_fonts/',
            dest: 'pdfjs-dist/',
          },
        ],
      }),
      createHtmlPlugin({
        inject: {
          data: {
            title: appName,
          },
        },
      }),
      !devPort && inspectorServer(),
    ],
    define: {
      __DESKTOP_TARGET__: JSON.stringify(desktopTarget),
      'import.meta.env.VITE_HARNESS_REVISION': JSON.stringify(harnessRevision),
    },
    resolve: {
      alias: {
        // Desktop builds use a trimmed route table; server builds keep the
        // complete route tree unchanged.
        '@/routes': path.resolve(
          __dirname,
          desktopTarget ? './src/routes.desktop.tsx' : './src/routes.tsx',
        ),
        // Mirror the backend's stub.go / *_ee.go split: OSS resolves the
        // logical seam to no-op stubs, while EE uses real src/ee files.
        // Desktop has no login/logout mutations; shared shell hooks use a
        // no-op seam so the login request module is not bundled.
        ...(desktopTarget
          ? {
              '@/hooks/use-login-request': path.resolve(
                __dirname,
                './src/hooks/desktop-session.ts',
              ),
            }
          : {}),
        '@/ee': path.resolve(__dirname, './src/ee-stub'),
        '@': path.resolve(__dirname, './src'),
        '@parent': path.resolve(__dirname, '../'),
      },
    },
    css: {
      modules: {
        localsConvention: 'camelCase',
      },
      postcss: './postcss.config.js',
      preprocessorOptions: {
        less: {
          javascriptEnabled: true,
          additionalData: `
            @import "@/less/variable.less";
            @import "@/less/mixins.less";
          `,
          modifyVars: {
            hack: `true; @import "@/less/index.less";`,
          },
        },
      },
    },
    server: {
      port: Number(env.PORT) || 9222,
      strictPort: false,
      hmr: {
        overlay: false,
      },
      proxy,
    },
    assetsInclude: ['**/*.md'],
    base: env.VITE_BASE_URL,
    publicDir: 'public',
    cacheDir:
      process.env.VITE_CACHE_DIR ||
      env.VITE_CACHE_DIR ||
      './node_modules/.vite-cache',
    optimizeDeps: {
      include: [
        'react',
        'react-dom',
        'react-router',
        'axios',
        'lodash',
        'dayjs',
      ],
      exclude: [],
      force: false,
    },
    build: {
      outDir: 'dist',
      assetsDir: 'assets',
      assetsInlineLimit: 4096,
      experimentalMinChunkSize: 30 * 1024,
      chunkSizeWarningLimit: 1000,
      rollupOptions: {
        onwarn(warning, warn) {
          if (warning.code === 'EMPTY_BUNDLE') {
            return;
          }
          warn(warning);
        },
        output: {
          manualChunks(id) {
            // if (id.includes('src/components')) {
            //   return 'components';
            // }

            if (id.includes('src/locales/') && id.endsWith('.ts')) {
              const match = id.match(/src\/locales\/([^/]+)\.ts$/);
              if (match) {
                return `locale-${match[1]}`;
              }
            }

            if (id.includes('node_modules')) {
              if (id.includes('node_modules/d3')) {
                return 'd3';
              }
              if (id.includes('node_modules/ajv')) {
                return 'ajv';
              }
              if (id.includes('node_modules/@antv')) {
                return 'antv';
              }
              const name = id
                .toString()
                .split('node_modules/')[1]
                .split('/')[0]
                .toString();
              if (['lodash', 'dayjs', 'date-fns', 'axios'].includes(name)) {
                return 'utils';
              }
              if (['@xmldom', 'xmlbuilder '].includes(name)) {
                return 'xml-js';
              }
              return name;
            }
          },
          chunkFileNames: 'chunk/js/[name]-[hash].js',
          entryFileNames: 'entry/js/[name]-[hash].js',
          assetFileNames: 'assets/[ext]/[name]-[hash].[ext]',
        },
        plugins: [],
        treeshake: true,
      },
      minify: resolveMinify(env.VITE_MINIFY),
      terserOptions: {
        compress: {
          drop_console: true, // delete console
          drop_debugger: true, // delete debugger
          pure_funcs: ['console.log'],
        },
        mangle: {
          // properties: {
          //   regex: /^_/,
          // },
          properties: false,
        },
        format: {
          comments: false, // Delete comments
        },
      },
      sourcemap: env.VITE_BUILD_SOURCEMAP !== 'false',
      cssCodeSplit: true,
      target: 'es2020',
    },
    esbuild: {
      tsconfigRaw: {
        compilerOptions: {
          strict: false,
          noImplicitAny: false,
          skipLibCheck: true,
        },
      },
    },
    entries: ['./src/main.tsx'],
  };
});
