# DESIGN.md — InferVK studio web UI

Direction:   quiet ink-on-paper instrument panel, hairline separation, single cold accent (#3f6f8f)
Mode/dials:  Operate · Expression 2 / Density 3 / Motion 1
Impact:      0 quiet (no signature; quality comes from alignment, states and type)
Reference:   none supplied — judged from the existing dark UI's information model; visual world replaced
Palette:     canvas #f7f7f6 / surface #ffffff / sunken #f1f1ef
             text #0b0b0c · text-2 #45454a · text-3 #737379
             border #e5e5e2 · border-strong #cbcbc6
             accent #3f6f8f (hover #315a76) · on-accent #fff · accent-soft #e9f0f5
             danger #a33b3b / #f9eeed · good = accent (#46718b / #e8eff4)
Type:        Ubuntu Mono (bundled latin subset) with the system CJK face as fallback; 13.5px body,
             11.5px meta, two weights (400/700); the same face sets the in-image watermark
Shape:       radius 5 (controls) / 7 (containers inside stage) / 10 (cards); 1px hairline borders only,
             no shadows except the canvas image
Density:     inputs 40px, compact inputs 32px, button 40px, section gap 24px, page gutter 24px;
             touch targets 44px on mobile; no card padding — sections use one 16px hairline rhythm
Asset rule:  wordmark only (logo-ink.svg in the chrome; the in-image mark is filled from path data, never a
             bitmap); its VK is #ac162c while the UI accent stays #5586a4; icons inline SVG at stroke 1.6/16px
Signature:   the wordmark + the watermark block (logo, steps_WxH_<checkpoint>, seed) — the dotted idle
             canvas is the only ornament

## Structure (v5)

Single job: generate one image and manage the assets around it. Desktop is a left nav rail (168px:
创作 / 管理) + control column (304px: prompt, 模型 with 自动 switch, 生成, then collapsible
LoRA/IP, 布局画框, 源图/重绘, 分段续跑, latent 解码) + a large canvas column.
The canvas is a contained box (`height: min(64dvh, 560px)`, 16px gutter, whitespace below) so it
never stretches edge-to-edge; the primary action row (生成图片 / 续跑 / 取消 + result strip) sits
directly beneath the canvas. The canvas is a Figma-style pan/zoom world: every generated or
uploaded image becomes a node (localStorage `InferVK.canvas.v1`), drag to move, wheel to zoom,
适应/100% to fit, 素材 to list, right-click a node for 设为源图 / 设为蒙版 / 设为 IP 参考 /
设为布局底图 / 下载 / 从画布移除.

Model section: 自动 is on by default — only a one-line summary of the auto-detected arch and
default model files is shown; switching it off expands the manual arch / UNet / DiT / Qwen / T5 /
VAE pickers. Output rail is toggled from the nav (输出 / 日志) and shows output path, watermark and log.

Compatibility: arch selector (auto / SD1.5 / SDXL / FLUX / Z-Image / MOSS), DiT/Qwen/T5 pickers,
MOSS layout JSON (draw boxes on #layoutCanvas), checkpoint/resume fields (续跑 button appears when
a job pauses with a checkpoint), LoRA/IP-adapter controls (ipImage wired from canvas nodes),
watermark, latent decode. Required fields always stay visible; only optional groups collapse.

## Motion

Tokens:      --dur-fast 120ms / --dur-base 200ms / --dur-slow 320ms
             --ease-out cubic-bezier(.16,1,.3,1)   (entrances, expansions)
             --ease-in  cubic-bezier(.4,0,1,1)     (exits)
             --ease-in-out cubic-bezier(.65,0,.35,1) (loops)
Rules:       transform + opacity only; every UI acknowledgement within 120–200ms
             press = translateY(1px) at 90ms; nothing animates layout properties
Inventory:   sheet slide (300ms ease-out in / ease-in out) · backdrop fade 200ms
             tab indicator cubic-bezier(.34,1.28,.64,1) 280ms with 32ms content cross-in
             panel cross-fade on tab change (pane-in 220ms, translateY 6px)
             progress sheen 1.4s linear loop while running · good pill dot pulse 2.4s
             image entrance 420ms (opacity + translateY 8px + scale .992)
             drag-to-dismiss follows the pointer 1:1, threshold 92px, no transition while dragging
Reduced:     prefers-reduced-motion collapses all durations to .01ms; sheet panel/backdrop/indicator
             drop transitions entirely

## Responsive

≤1240px:     2 columns (params | canvas), output rail wraps to a full-width 3-up strip
≤900px:      canvas-first single column. All three panes move into a bottom sheet mounted on <body>;
             a fixed 44px toolbar holds 参数 / 提示词 / 生成. Layout height is pinned to
             100dvh − topbar − 68px so the canvas fills the viewport and the page never scrolls.
             Sheet: three panes share one scroll container, switched by data-view on .sheet.
Verification: 390 / 768 / 1024 / 1280 / 1440 — light and dark, scrollWidth equals viewport at every
             breakpoint, zero console errors, keyboard path complete, pane display state asserted.
