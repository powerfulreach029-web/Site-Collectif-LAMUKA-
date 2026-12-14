import { defineConfig } from 'vite';
import fs from 'fs';
import path from 'path';

function copyMediaPipeWasm() {
  return {
    name: 'copy-mediapipe-wasm',
    buildStart() {
      const srcDir = path.resolve('node_modules/@mediapipe/tasks-vision/wasm');
      const destDir = path.resolve('public/mediapipe/wasm');
      if (!fs.existsSync(srcDir)) return;
      fs.mkdirSync(destDir, { recursive: true });
      for (const file of fs.readdirSync(srcDir)) {
        const srcFile = path.join(srcDir, file);
        const destFile = path.join(destDir, file);
        if (fs.statSync(srcFile).isFile()) {
          fs.copyFileSync(srcFile, destFile);
        }
      }
    },
  };
}

export default defineConfig({
  plugins: [copyMediaPipeWasm()],
  server: {
    host: '0.0.0.0',
    port: 3000,
    allowedHosts: true,
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
});
