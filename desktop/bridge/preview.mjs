import { access } from "node:fs/promises";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const require = createRequire(new URL("../../web/package.json", import.meta.url));
const { preview } = await import(pathToFileURL(require.resolve("vite")).href);
const host = process.env.RAGFLOW_PREVIEW_HOST || "127.0.0.1";
const port = Number(process.env.RAGFLOW_PREVIEW_PORT || 15173);
const apiPort = Number(process.env.RAGFLOW_DESKTOP_API_PORT || 19380);
const dist = resolve(
  process.env.RAGFLOW_PREVIEW_DIST ||
    fileURLToPath(new URL("../../web/dist-desktop", import.meta.url)),
);

for (const value of [port, apiPort]) {
  if (!Number.isInteger(value) || value < 1 || value > 65535) {
    throw new Error("Preview and desktop API ports must be between 1 and 65535.");
  }
}
await access(resolve(dist, "index.html"));

function fail(response, status, message) {
  if (response.headersSent || response.writableEnded) return;
  response.writeHead(status, {
    "Content-Type": "application/json",
    "Cache-Control": "no-store",
  });
  response.end(JSON.stringify({ code: status, message }));
}

const server = await preview({
  configFile: false,
  envFile: false,
  root: resolve(dist, ".."),
  build: { outDir: dist },
  preview: {
    host,
    port,
    strictPort: true,
    cors: false,
    proxy: {
      "^/(api|v1)(/|$|\\?)": {
        target: `http://127.0.0.1:${apiPort}`,
        changeOrigin: true,
        proxyTimeout: 30_000,
        configure(proxy) {
          proxy.on("error", (_error, _request, response) => {
            fail(response, 502, "The local desktop API is unavailable.");
          });
        },
      },
    },
  },
  plugins: [
    {
      name: "desktop-preview-api-boundary",
      configurePreviewServer(previewServer) {
        previewServer.middlewares.use((request, response, next) => {
          let url;
          let pathname;
          try {
            url = new URL(request.url, "http://localhost");
            pathname = decodeURIComponent(url.pathname);
          } catch {
            fail(response, 400, "Invalid request URL.");
            return;
          }
          const apiPath = /^\/(api|v1)(\/|$)/;
          if (!apiPath.test(pathname) && !apiPath.test(request.url.split("?")[0])) {
            next();
            return;
          }
          if (pathname !== url.pathname || url.pathname !== request.url.split("?")[0]) {
            fail(response, 400, "API paths must use their canonical form.");
            return;
          }
          // Desktop APIs grant the local owner ambient authority.
          const peer = request.socket.remoteAddress;
          let localHost = false;
          try {
            localHost = ["127.0.0.1", "localhost", "[::1]"].includes(
              new URL(`http://${request.headers.host}`).hostname,
            );
          } catch {
            // A malformed Host is never a local desktop API authority.
          }
          const origin = request.headers.origin;
          if (
            !["127.0.0.1", "::1", "::ffff:127.0.0.1"].includes(peer) ||
            !localHost ||
            (origin && origin !== `http://${request.headers.host}`) ||
            (request.headers["sec-fetch-site"] &&
              !["same-origin", "none"].includes(request.headers["sec-fetch-site"]))
          ) {
            fail(response, 403, "Product APIs are available only from a local desktop browser.");
            return;
          }
          if (/^\/api\/v1\/admin(\/|$)/.test(pathname)) {
            fail(response, 403, "Administrative APIs are unavailable in this preview.");
            return;
          }
          next();
        });
      },
    },
  ],
});

server.printUrls();
process.once("SIGINT", async () => {
  await server.close();
});
