import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

const projectDirectory = dirname(fileURLToPath(import.meta.url));

export default defineConfig(({ command }) => ({
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          minSize: 20000,
          groups: [
            {
              name: 'vendor',
              test: /node_modules[\\/]/,
              maxSize: 400000
            }
          ]
        }
      }
    }
  },
  server: {
    host: 'localhost',
    port: 5174,
    strictPort: true,
    ...(command === 'serve'
      ? {
          https: {
            key: readFileSync(resolve(projectDirectory, 'certs/localhost-key.pem')),
            cert: readFileSync(resolve(projectDirectory, 'certs/localhost-cert.pem'))
          }
        }
      : {})
  }
}));
