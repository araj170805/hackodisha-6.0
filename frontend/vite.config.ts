import { createReadStream, copyFileSync, mkdirSync, existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

const frontendRoot = dirname(fileURLToPath(import.meta.url));
const repositoryRoot = resolve(frontendRoot, "..");
const modelNames = ["sign_classifier_pruned_int8.onnx"];
const ortDistDir = resolve(frontendRoot, "node_modules", "onnxruntime-web", "dist");
const mpWasmDir = resolve(frontendRoot, "node_modules", "@mediapipe", "tasks-vision", "wasm");

function copyMatchingFiles(srcDir: string, dstDir: string, predicate: (name: string) => boolean) {
  if (!existsSync(srcDir)) return;
  mkdirSync(dstDir, { recursive: true });
  for (const entry of readdirSync(srcDir)) {
    if (predicate(entry)) {
      copyFileSync(resolve(srcDir, entry), resolve(dstDir, entry));
    }
  }
}

function serveStaticDir(prefix: string, dir: string, allowed: (name: string) => boolean) {
  return (request: { url?: string }, response: { statusCode: number; setHeader: (k: string, v: string) => void; end: (msg?: string) => void }, next: () => void) => {
    const requested = basename((request.url ?? "").split("?")[0] ?? "");
    if (!requested || !allowed(requested)) {
      next();
      return;
    }
    const filePath = resolve(dir, requested);
    if (!existsSync(filePath)) {
      next();
      return;
    }
    if (requested.endsWith(".wasm")) {
      response.setHeader("Content-Type", "application/wasm");
    } else if (requested.endsWith(".mjs") || requested.endsWith(".js")) {
      response.setHeader("Content-Type", "text/javascript; charset=utf-8");
    } else {
      response.setHeader("Content-Type", "application/octet-stream");
    }
    createReadStream(filePath).pipe(response as unknown as NodeJS.WritableStream);
  };
}

function recognitionAssets(): Plugin {
  return {
    name: "signalcare-recognition-assets",
    configureServer(server) {
      server.middlewares.use("/models", (request, response, next) => {
        const requested = basename((request.url ?? "").split("?")[0] ?? "");
        if (!modelNames.includes(requested)) {
          next();
          return;
        }
        const modelPath = resolve(repositoryRoot, "artifacts", "models", requested);
        if (!existsSync(modelPath)) {
          response.statusCode = 404;
          response.end("Recognition model is unavailable");
          return;
        }
        response.setHeader("Content-Type", "application/octet-stream");
        createReadStream(modelPath).pipe(response);
      });
      server.middlewares.use("/ort", serveStaticDir("/ort", ortDistDir, (n) => n.startsWith("ort-wasm") && (n.endsWith(".wasm") || n.endsWith(".mjs") || n.endsWith(".js"))));
      server.middlewares.use("/mediapipe-wasm", serveStaticDir("/mediapipe-wasm", mpWasmDir, (n) => n.startsWith("vision_wasm") && (n.endsWith(".wasm") || n.endsWith(".js"))));
    },
    closeBundle() {
      const modelDirectory = resolve(frontendRoot, "dist", "models");
      mkdirSync(modelDirectory, { recursive: true });
      for (const modelName of modelNames) {
        const source = resolve(repositoryRoot, "artifacts", "models", modelName);
        if (existsSync(source)) {
          copyFileSync(source, resolve(modelDirectory, modelName));
        }
      }
      copyMatchingFiles(ortDistDir, resolve(frontendRoot, "dist", "ort"), (n) => n.startsWith("ort-wasm") && (n.endsWith(".wasm") || n.endsWith(".mjs") || n.endsWith(".js")));
      copyMatchingFiles(mpWasmDir, resolve(frontendRoot, "dist", "mediapipe-wasm"), (n) => n.startsWith("vision_wasm") && (n.endsWith(".wasm") || n.endsWith(".js")));
    },
  };
}

function precacheAppAssets(): Plugin {
  return {
    name: "signalcare-precache-app-assets",
    closeBundle() {
      const indexPath = resolve(frontendRoot, "dist", "index.html");
      const serviceWorkerPath = resolve(frontendRoot, "dist", "sw.js");
      if (!existsSync(indexPath) || !existsSync(serviceWorkerPath)) {
        throw new Error("Could not locate the app entry or service worker in the production bundle.");
      }
      const entryHtml = readFileSync(indexPath, "utf8");
      const assets = Array.from(entryHtml.matchAll(/(?:src|href)="([^"]+)"/g), (match) => match[1])
        .filter((path): path is string => Boolean(path && path.startsWith("/assets/") && /\.(?:js|css)$/.test(path)));
      const serviceWorkerSource = readFileSync(serviceWorkerPath, "utf8");
      const marker = "const PRECACHE_ASSETS = [];";
      if (!serviceWorkerSource.includes(marker)) {
        throw new Error("Could not inject the production app assets into the service worker.");
      }
      writeFileSync(serviceWorkerPath, serviceWorkerSource.replace(
        marker,
        `const PRECACHE_ASSETS = ${JSON.stringify(assets)};`,
      ));
    },
  };
}

export default defineConfig({
  plugins: [react(), recognitionAssets(), precacheAppAssets()],
  resolve: {
    alias: {
      "@signalcare/recognition": resolve(repositoryRoot, "packages", "recognition", "src", "index.ts"),
      "@mediapipe/tasks-vision": resolve(frontendRoot, "node_modules", "@mediapipe", "tasks-vision"),
      "onnxruntime-web": resolve(frontendRoot, "node_modules", "onnxruntime-web"),
    },
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  server: {
    port: 5173,
    strictPort: true,
    fs: { allow: [repositoryRoot] },
  },
  build: {
    outDir: "dist",
    sourcemap: true,
  },
});
