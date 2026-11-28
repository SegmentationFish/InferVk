# sdvk promo

A 36 second product teaser for **sdvk studio**, the image-generation side of the
engine, built with [Remotion](https://remotion.dev).

## Story

| time | beat |
|------|------|
| 0–5 s | wordmark: *sdvk — image generation, on your own GPU* |
| 4.6–10 s | "Stable Diffusion XL. No CUDA." — a compute engine written from scratch |
| 10–19 s | the real WebUI (`public/ui.png`) with model / prompt / generate highlighted |
| 18–25 s | prompt → image, 768 × 1024, 20 steps, under two minutes on a RX 580 |
| 24–31 s | the same character in a new scene and pose (IP-Adapter), two real renders |
| 30–36 s | how to run it: `sdvk-server.cmd` → `http://127.0.0.1:7500`, end card |

Everything on screen is real output: `public/ui.png` is a screenshot of the shipped
web UI, `char1.png` / `char2.png` are renders from `output/`.

## Render

```bash
# once
pnpm install
# preview the timeline in a browser
node node_modules/@remotion/cli/remotion-cli.js studio src/index.ts
# mp4 (Chrome is used as the headless browser)
node node_modules/@remotion/cli/remotion-cli.js render src/index.ts Promo \
  out/sdvk-promo.mp4 --codec=h264 --crf=17 \
  --browser-executable="C:\Program Files\Google\Chrome\Application\chrome.exe"
# a single frame
node node_modules/@remotion/cli/remotion-cli.js still src/index.ts Promo out/f.png --frame=480
```

`ESBUILD_BINARY_PATH` may need to point at the pnpm store copy of `esbuild.exe`
when the postinstall script was skipped:

```powershell
$env:ESBUILD_BINARY_PATH = (Resolve-Path "node_modules\.pnpm\@esbuild+win32-x64@0.25.0\node_modules\@esbuild\win32-x64\esbuild.exe").Path
```

## Files

- `src/Promo.tsx` — every scene; timing is expressed in absolute frames at 30 fps
- `src/Root.tsx` — the composition (1920 × 1080, 30 fps, 1080 frames)
- `src/index.ts` — Remotion entry point
- `public/` — the screenshot and the two renders used in the video
