import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const puppeteer = require('C:/Users/Administrator/.workbuddy/binaries/node/workspace/node_modules/puppeteer-core');

const url = 'http://127.0.0.1:7611/';
const outDir = 'D:/Administrator/Documents/Projects/sdvk/output/';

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
await page.goto(url, { waitUntil: 'networkidle2' });
await page.evaluate(() => localStorage.clear());
await page.goto(url, { waitUntil: 'networkidle2' });
await new Promise((r) => setTimeout(r, 600));

await page.screenshot({ path: outDir + 'ui-state-empty-1440.png', fullPage: true });

await page.type('#prompt', 'masterpiece, best quality, 1girl, solo, silver hair, night city, rim light');
await page.type('#negative', 'worst quality, low quality, watermark');
await page.click('#generateBtn');
await new Promise((r) => setTimeout(r, 900));
await page.screenshot({ path: outDir + 'ui-state-running-1440.png', fullPage: true });

await page.evaluate(() => {
  const path = '/api/image?path=' + encodeURIComponent('output/amiya.png');
  const r = document.getElementById('result');
  r.src = path; r.hidden = false;
  document.getElementById('placeholder').hidden = true;
  const d = document.getElementById('download');
  d.href = path; d.hidden = false;
  document.getElementById('openOut').disabled = false;
  document.getElementById('lastOut').textContent = 'E:/Administrator/Documents/Projects/sdvk/output/amiya.png';
  document.getElementById('metaSize').textContent = '768×1024';
  document.getElementById('metaSeed').textContent = '114514';
  document.getElementById('metaTime').textContent = '116.4 s';
  document.getElementById('metaSpeed').textContent = '5.82 s/step';
  const js = document.getElementById('jobState');
  js.textContent = '完成'; js.className = 'pill good';
  document.getElementById('progressWrap').hidden = true;
});
await new Promise((r) => setTimeout(r, 800));
await page.screenshot({ path: outDir + 'ui-state-done-1440.png', fullPage: true });

await page.click('#generateBtn').catch(() => {});
await page.evaluate(() => {
  const n = document.getElementById('notice');
  document.getElementById('noticeText').textContent = '生成失败：vulkan: cannot allocate 900.0 MB device-local memory (OUT_OF_DEVICE_MEMORY)';
  n.className = 'notice bad'; n.hidden = false;
});
await new Promise((r) => setTimeout(r, 300));
await page.screenshot({ path: outDir + 'ui-state-error-1440.png', fullPage: true });

for (const w of [1024, 768, 390]) {
  await page.setViewport({ width: w, height: w > 500 ? 800 : 844, deviceScaleFactor: 1 });
  await new Promise((r) => setTimeout(r, 500));
  await page.screenshot({ path: outDir + `ui-state-done-${w}.png`, fullPage: w !== 390 });
  const o = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, cw: document.documentElement.clientWidth }));
  console.log(w, 'scrollW', o.sw, 'clientW', o.cw, o.sw > o.cw ? 'OVERFLOW' : 'ok');
}

const c = await page.evaluate(() => {
  const pick = (sel, prop) => { const e = document.querySelector(sel); return e ? getComputedStyle(e)[prop] : 'n/a'; };
  return {
    bodyFont: pick('body', 'fontSize'),
    bodyBg: pick('body', 'backgroundColor'),
    inputH: pick('#steps', 'height'),
    inputFont: pick('#steps', 'fontSize'),
    cardRadius: pick('.card', 'borderRadius'),
    btnPrimaryH: pick('#generateBtn', 'height'),
    mutedColor: pick('.hint', 'color'),
    activeEl: document.activeElement ? document.activeElement.id || document.activeElement.tagName : 'none',
  };
});
console.log(JSON.stringify(c, null, 1));
console.log(errors.length ? 'ERRORS:\n' + errors.join('\n') : 'no console errors');
await browser.close();
