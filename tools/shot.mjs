import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const puppeteer = require('C:/Users/Administrator/.workbuddy/binaries/node/workspace/node_modules/puppeteer-core');

const url = process.argv[2] || 'http://127.0.0.1:7611/';
const out = process.argv[3] || 'D:/Administrator/Documents/Projects/sdvk/output/webui-shot.png';
const widths = (process.argv[4] || '1440x900,1024x768').split(',');
const full = process.argv[5] !== 'nofull';

const browser = await puppeteer.launch({
  executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless: 'new',
  args: ['--no-sandbox', '--force-device-scale-factor=1', '--hide-scrollbars'],
  defaultViewport: { width: 1440, height: 900 },
});
const page = await browser.newPage();
const errors = [];
page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
page.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
page.on('requestfailed', (r) => errors.push('reqfail: ' + r.url() + ' ' + (r.failure()?.errorText || '')));

for (const w of widths) {
  const [ww, hh] = w.split('x').map(Number);
  await page.setViewport({ width: ww, height: hh, deviceScaleFactor: 1 });
  await page.goto(url, { waitUntil: 'networkidle2' });
  await new Promise((r) => setTimeout(r, 600));
  const path = out.replace(/\.png$/, `-${ww}.png`);
  await page.screenshot({ path, fullPage: full });
  const overflow = await page.evaluate(() => ({
    scrollW: document.documentElement.scrollWidth,
    clientW: document.documentElement.clientWidth,
    scrollH: document.documentElement.scrollHeight,
  }));
  console.log(`${ww}x${hh} -> ${path}  scrollW=${overflow.scrollW} clientW=${overflow.clientW} scrollH=${overflow.scrollH}`);
}

if (errors.length) console.log('ERRORS:\n' + errors.join('\n'));
else console.log('no console errors');
await browser.close();
