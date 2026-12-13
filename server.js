import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const distDir = path.join(__dirname, 'dist');
const staticDir = fs.existsSync(path.join(distDir, 'index.html')) ? distDir : __dirname;

app.use(express.static(staticDir));

app.use((req, res, next) => {
  if (req.method === 'GET') {
    return res.sendFile(path.join(staticDir, 'index.html'));
  }
  next();
});

app.listen(PORT, '0.0.0.0', () => {
  console.log(`Server running on http://0.0.0.0:${PORT}`);
});
