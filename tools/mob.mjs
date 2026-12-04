import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const puppeteer = require('C:/Users/Administrator/.workbuddy/binaries/node/workspace/node_modules/puppeteer-core');

const url = 'http://127.0.0.1:7611/';
const outDir = 'D:/Administrator/Documents/Projects/sdvk/output/';
const IMG = '/api/image?path=' + encodeURIComponent('output/amiya.png');

const browser = await puppeteer.launch({
  executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless: 'new',
  args: ['--no-sandbox', '--force-device-scale-factor=1', '--hide-scrollbars'],
});
const errors = [];
const watch = (p) => {
  p.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text()); });
  p.on('pageerror', (e) => errors.push('pageerror: ' + e.message));
};

async function fillResult(p, withImg) {
  await p.evaluate((src, img) => {
    if (img) {
      const r = document.getElementById('result');
      r.src = src; r.hidden = false;
      document.getElementById('placeholder').hidden = true;
      const d = document.getElementById('download');
      d.href = src; d.hidden = false;
      document.getElementById('openOut').disabled = false;
      document.getElementById('lastOut').textContent = 'E:/projects/sdvk/output/amiya.png';
      document.getElementById('metaSize').textContent = '768×1024';
      document.getElementById('metaSeed').textContent = '114514';
      document.getElementById('metaTime').textContent = '116.4 s';
      document.getElementById('metaSpeed').textContent = '5.82 s/step';
      const js = document.getElementById('jobState');
      js.textContent = '完成'; js.className = 'pill good';
    }
  }, IMG, withImg);
}

const geoOf = (p) => p.evaluate(() => {
  const g = (sel) => {
    const n = document.querySelector(sel);
    if (!n) return null;
    const r = n.getBoundingClientRect();
    return [Math.round(r.top), Math.round(r.height)];
  };
  return {
    scrollW: document.documentElement.scrollWidth,
    scrollH: document.documentElement.scrollHeight,
    vh: window.innerHeight,
    stage: g('#stage'),
    mobar: g('#mobar'),
    panesInSheet: document.querySelectorAll('#sheetBody > .pane').length,
    paneSetupDisplay: getComputedStyle(document.querySelector('.pane-setup')).display,
    panePromptDisplay: getComputedStyle(document.querySelector('.pane-prompt')).display,
    paneInfoDisplay: getComputedStyle(document.querySelector('.pane-info')).display,
    view: document.getElementById('sheet').dataset.view || '',
  };
});

const m = await browser.newPage();
watch(m);
await m.setViewport({ width: 390, height: 844, deviceScaleFactor: 2 });
await m.goto(url, { waitUntil: 'networkidle2' });
await m.evaluate(() => localStorage.clear());
await m.reload({ waitUntil: 'networkidle2' });
await new Promise((r) => setTimeout(r, 900));
await m.screenshot({ path: outDir + 'm6-empty.png' });
console.log('390 empty', JSON.stringify(await geoOf(m)));

await fillResult(m, true);
await new Promise((r) => setTimeout(r, 900));
await m.screenshot({ path: outDir + 'm6-result.png' });

await m.click('#setupBtn');
await new Promise((r) => setTimeout(r, 420));
await m.screenshot({ path: outDir + 'm6-sheet-setup.png' });
console.log('sheet setup', JSON.stringify(await geoOf(m)));

await m.click('.sheet-tab[data-view="prompt"]');
await new Promise((r) => setTimeout(r, 110));
await m.screenshot({ path: outDir + 'm6-sheet-tabmid.png' });
await new Promise((r) => setTimeout(r, 380));
await m.screenshot({ path: outDir + 'm6-sheet-prompt.png' });
console.log('sheet prompt', JSON.stringify(await geoOf(m)));

await m.click('.sheet-tab[data-view="info"]');
await new Promise((r) => setTimeout(r, 420));
await m.screenshot({ path: outDir + 'm6-sheet-info.png' });
console.log('sheet info', JSON.stringify(await geoOf(m)));

await m.keyboard.press('Escape');
await new Promise((r) => setTimeout(r, 420));
console.log('after esc', JSON.stringify(await geoOf(m)));
await m.screenshot({ path: outDir + 'm6-closed.png' });

await m.click('#dirBtn');
await new Promise((r) => setTimeout(r, 320));
await m.screenshot({ path: outDir + 'm6-dir-open.png' });
await m.keyboard.press('Escape');

await m.setViewport({ width: 768, height: 1024, deviceScaleFactor: 1 });
await new Promise((r) => setTimeout(r, 700));
await m.screenshot({ path: outDir + 'm6-768.png' });
console.log('768', JSON.stringify(await geoOf(m)));

const d = await browser.newPage();
watch(d);
await d.setViewport({ width: 1440, height: 900, deviceScaleFactor: 1 });
await d.goto(url, { waitUntil: 'networkidle2' });
await new Promise((r) => setTimeout(r, 800));
await fillResult(d, true);
await new Promise((r) => setTimeout(r, 700));
await d.screenshot({ path: outDir + 'd6-done.png', fullPage: true });
console.log('desktop', JSON.stringify(await d.evaluate(() => ({
  mobarHidden: document.getElementById('mobar').hidden,
  sheetHidden: document.getElementById('sheet').hidden,
  layoutChildren: [...document.querySelector('.layout').children].map((n) => n.className),
  panesInBody: document.querySelectorAll('body > .sheet').length,
  paneInfoDisplay: getComputedStyle(document.querySelector('.pane-info')).display,
  dirbtn: getComputedStyle(document.getElementById('dirBtn')).display,
  outline: document.querySelector('.rail-right') ? document.querySelector('.rail-right').offsetHeight : -1,
}))));

const t = await browser.newPage();
watch(t);
await t.setViewport({ width: 1100, height: 900, deviceScaleFactor: 1 });
await t.goto(url, { waitUntil: 'networkidle2' });
await new Promise((r) => setTimeout(r, 700));
await t.screenshot({ path: outDir + 't6-1100.png', fullPage: true });

console.log(errors.length ? 'ERRORS:\n' + errors.join('\n') : 'no console errors');
await browser.close();
