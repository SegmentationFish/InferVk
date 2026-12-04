import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const puppeteer = require('C:/Users/Administrator/.workbuddy/binaries/node/workspace/node_modules/puppeteer-core');

const url = 'http://127.0.0.1:7611/';
const outDir = 'D:/Administrator/Documents/Projects/sdvk/output/';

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

async function simulate(p, state) {
  await p.evaluate((s) => {
    const set = (id, v) => { const n = document.getElementById(id); if (n) n.textContent = v; };
    const stage = document.getElementById('stage');
    if (s === 'running') {
      stage.classList.add('running');
      document.getElementById('progressWrap').hidden = false;
      set('progressText', 'step 12/20');
      set('progressPct', '60%');
      document.getElementById('bar').style.width = '60%';
      set('genInfo', 'step 12/20 · 5.82 s/step');
      const g = document.getElementById('generateBtn');
      g.disabled = true; g.textContent = '生成中';
      document.getElementById('cancelBtn').disabled = false;
      const js = document.getElementById('jobState');
      js.textContent = '生成中'; js.className = 'pill muted';
    }
    if (s === 'error') {
      const n = document.getElementById('notice');
      set('noticeText', '生成失败：VK_ERROR_OUT_OF_DEVICE_MEMORY — 显存不足，请降低分辨率');
      n.className = 'notice bad'; n.hidden = false;
      const js = document.getElementById('jobState');
      js.textContent = '失败'; js.className = 'pill bad';
    }
    if (s === 'done') {
      const src = '/api/image?path=' + encodeURIComponent('output/amiya.png');
      const r = document.getElementById('result');
      r.src = src; r.hidden = false;
      document.getElementById('placeholder').hidden = true;
      const d = document.getElementById('download');
      d.href = src; d.hidden = false;
      document.getElementById('openOut').disabled = false;
      set('lastOut', 'E:/projects/sdvk/output/amiya.png');
      set('metaSize', '768×1024');
      set('metaSeed', '114514');
      set('metaTime', '116.4 s');
      set('metaSpeed', '5.82 s/step');
      const js = document.getElementById('jobState');
      js.textContent = '完成'; js.className = 'pill good';
    }
  }, state);
}

for (const [w, h, tag] of [[1440, 900, 'd'], [390, 844, 'm']]) {
  const p = await browser.newPage();
  watch(p);
  await p.setViewport({ width: w, height: h, deviceScaleFactor: w < 500 ? 2 : 1 });
  await p.goto(url, { waitUntil: 'networkidle2' });
  await p.evaluate(() => localStorage.clear());
  await p.reload({ waitUntil: 'networkidle2' });
  await new Promise((r) => setTimeout(r, 700));

  for (const s of ['running', 'error', 'done']) {
    await simulate(p, s);
    await new Promise((r) => setTimeout(r, 500));
    if (w < 500 && (s === 'error' || s === 'running')) {
      await p.click('#mobInfoBtn');
      await new Promise((r) => setTimeout(r, 420));
      await p.screenshot({ path: `${outDir}s7-${tag}-${s}-info.png` });
      await p.click('.sheet-tab[data-view="setup"]');
      await new Promise((r) => setTimeout(r, 420));
      await p.screenshot({ path: `${outDir}s7-${tag}-${s}-setup.png` });
      await p.keyboard.press('Escape');
      await new Promise((r) => setTimeout(r, 420));
    }
    await p.screenshot({ path: `${outDir}s7-${tag}-${s}.png`, fullPage: w > 500 });
  }

  const box = await p.evaluate(() => ({
    scrollW: document.documentElement.scrollWidth,
    scrollH: document.documentElement.scrollHeight,
    vw: window.innerWidth, vh: window.innerHeight,
  }));
  console.log(tag, JSON.stringify(box));
  await p.close();
}

console.log(errors.length ? 'ERRORS:\n' + errors.join('\n') : 'no console errors');
await browser.close();
