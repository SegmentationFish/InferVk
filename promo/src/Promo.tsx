import React from "react";
import {
  AbsoluteFill,
  Easing,
  Img,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

const C = {
  bg: "#04050A",
  ink: "#F5F8FF",
  dim: "#98A2B8",
  faint: "#4B5468",
  blue: "#5AA9FF",
  violet: "#9A7CFF",
};

const FONT =
  '-apple-system, "SF Pro Display", "Segoe UI Variable Display", "Segoe UI", Inter, Helvetica, Arial, sans-serif';

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
const fadeIn = (f: number, at: number, dur = 14) => clamp01((f - at) / dur);
const vis = (f: number, a: number, b: number) =>
  Math.min(fadeIn(f, a, 16), 1 - clamp01((f - (b - 18)) / 18));

const rise = (f: number, fps: number, delay: number, dist = 26) => {
  const s = spring({ frame: f - delay, fps, config: { damping: 200, mass: 0.6 } });
  return {
    opacity: clamp01(s),
    transform: `translateY(${(1 - s) * dist}px)`,
  } as React.CSSProperties;
};

// ---------------------------------------------------------------------------
const Backdrop: React.FC = () => {
  const f = useCurrentFrame();
  const t = f / 30;
  const x = 50 + 15 * Math.sin(t * 0.17);
  const y = 44 + 11 * Math.cos(t * 0.13);
  return (
    <AbsoluteFill style={{ background: C.bg }}>
      <AbsoluteFill
        style={{
          background: `radial-gradient(60% 55% at ${x}% ${y}%, rgba(90,169,255,0.16), rgba(4,5,10,0) 72%)`,
        }}
      />
      <AbsoluteFill
        style={{
          background: `radial-gradient(48% 44% at ${102 - x}% ${104 - y}%, rgba(154,124,255,0.13), rgba(4,5,10,0) 70%)`,
        }}
      />
      <div
        style={{
          position: "absolute",
          left: 0,
          right: 0,
          top: `${((f * 0.055) % 130) - 12}%`,
          height: 1,
          background:
            "linear-gradient(90deg, rgba(90,169,255,0) 0%, rgba(90,169,255,0.3) 45%, rgba(154,124,255,0.3) 55%, rgba(154,124,255,0) 100%)",
        }}
      />
    </AbsoluteFill>
  );
};

// a still with continuous camera movement inside its frame
const KenBurns: React.FC<{
  src: string;
  from?: number;
  to?: number;
  panX?: number;
  panY?: number;
  rotate?: number;
  blurFrom?: number;
}> = ({ src, from = 1.0, to = 1.12, panX = 0, panY = 0, rotate = 0, blurFrom = 0 }) => {
  const f = useCurrentFrame();
  const p = clamp01(f / 320);
  const scale = from + (to - from) * p;
  const blur = blurFrom * (1 - clamp01(f / 45));
  return (
    <AbsoluteFill style={{ overflow: "hidden" }}>
      <Img
        src={staticFile(src)}
        style={{
          width: "100%",
          height: "100%",
          objectFit: "cover",
          transform: `scale(${scale}) translate(${(p - 0.5) * panX}px, ${(p - 0.5) * panY}px) rotate(${rotate}deg)`,
          filter: blur > 0.05 ? `blur(${blur.toFixed(2)}px)` : undefined,
        }}
      />
    </AbsoluteFill>
  );
};

const Ring: React.FC<{ x: number; y: number; w: number; h: number; at: number; label: string }> = ({
  x,
  y,
  w,
  h,
  at,
  label,
}) => {
  const f = useCurrentFrame();
  const o = fadeIn(f, at, 12) * (1 - fadeIn(f, at + 150, 18));
  if (o <= 0.001) return null;
  const sc = interpolate(fadeIn(f, at, 16), [0, 1], [1.05, 1]);
  return (
    <>
      <div
        style={{
          position: "absolute",
          left: x - 10,
          top: y - 8,
          width: w + 20,
          height: h + 16,
          borderRadius: 12,
          border: "2px solid rgba(90,169,255,0.95)",
          boxShadow: "0 0 36px rgba(90,169,255,0.4), inset 0 0 22px rgba(90,169,255,0.12)",
          opacity: o,
          transform: `scale(${sc})`,
        }}
      />
      <div
        style={{
          position: "absolute",
          left: x - 10,
          top: y - 42,
          fontFamily: FONT,
          fontSize: 19,
          letterSpacing: 1.8,
          textTransform: "uppercase",
          color: "#fff",
          background: "rgba(8,11,20,0.94)",
          border: "1px solid rgba(90,169,255,0.55)",
          borderRadius: 7,
          padding: "5px 11px",
          boxShadow: "0 6px 22px rgba(0,0,0,0.5)",
          opacity: o,
          whiteSpace: "nowrap",
        }}
      >
        {label}
      </div>
    </>
  );
};

// ---------------------------------------------------------------------------
const SceneIntro: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const s = spring({ frame: f, fps, config: { damping: 200 } });
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center" }}>
      <div
        style={{
          fontFamily: FONT,
          fontSize: 208,
          fontWeight: 700,
          letterSpacing: interpolate(s, [0, 1], [13, -10]),
          background: `linear-gradient(94deg, ${C.ink} 34%, ${C.blue} 64%, ${C.violet} 92%)`,
          WebkitBackgroundClip: "text",
          WebkitTextFillColor: "transparent",
          opacity: clamp01(s),
          transform: `translateY(${(1 - s) * 28}px) scale(${0.98 + 0.02 * s})`,
        }}
      >
        sdvk
      </div>
      <div
        style={{
          ...rise(f, fps, 16, 16),
          marginTop: 10,
          fontFamily: FONT,
          fontSize: 38,
          color: C.dim,
          letterSpacing: 0.6,
        }}
      >
        image generation, on your own GPU
      </div>
    </AbsoluteFill>
  );
};

const SceneClaim: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center" }}>
      <div style={{ ...rise(f, fps, 6), fontFamily: FONT, fontSize: 100, fontWeight: 650, letterSpacing: -2.6, color: C.ink }}>
        Stable Diffusion XL.
      </div>
      <div
        style={{
          ...rise(f, fps, 26),
          marginTop: 22,
          fontFamily: FONT,
          fontSize: 100,
          fontWeight: 650,
          letterSpacing: -2.6,
          background: `linear-gradient(92deg, ${C.blue}, ${C.violet})`,
          WebkitBackgroundClip: "text",
          WebkitTextFillColor: "transparent",
        }}
      >
        No CUDA.
      </div>
      <div
        style={{
          ...rise(f, fps, 52, 12),
          marginTop: 42,
          fontFamily: FONT,
          fontSize: 30,
          color: C.faint,
          letterSpacing: 0.8,
        }}
      >
        8 GB of VRAM. Nothing else required.
      </div>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------------------
const UI_W = 1344;
const UI_H = 840;

const SceneUI: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const s = spring({ frame: f - 2, fps, config: { damping: 200, mass: 0.8 } });
  const scale = 0.96 + 0.04 * s + 0.02 * clamp01(f / 260);
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center" }}>
      <div style={{ ...rise(f, fps, 6, 12), position: "absolute", top: 44, textAlign: "center" }}>
        <div style={{ fontFamily: FONT, fontSize: 34, color: C.ink, fontWeight: 600, letterSpacing: -0.4 }}>
          sdvk studio
        </div>
        <div style={{ fontFamily: FONT, fontSize: 22, color: C.dim, marginTop: 8 }}>
          a local web UI — one server, one browser tab
        </div>
      </div>
      <div
        style={{
          position: "relative",
          width: UI_W,
          height: UI_H,
          transform: `scale(${scale})`,
          borderRadius: 18,
          overflow: "hidden",
          boxShadow: "0 40px 130px rgba(0,0,0,0.7), 0 0 0 1px rgba(255,255,255,0.08)",
        }}
      >
        <Img src={staticFile("ui.png")} style={{ width: UI_W, height: UI_H, display: "block" }} />
        <Ring x={0.113 * UI_W} y={0.157 * UI_H} w={0.152 * UI_W} h={0.026 * UI_H} at={16} label="model" />
        <Ring x={0.203 * UI_W} y={0.147 * UI_H} w={0.598 * UI_W} h={0.105 * UI_H} at={44} label="prompt" />
        <Ring x={0.2 * UI_W} y={0.885 * UI_H} w={0.065 * UI_W} h={0.032 * UI_H} at={74} label="generate" />
      </div>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------------------
const STEP_STAGES = ["step04.png", "step10.png", "step28.png"];

const SceneDenoise: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const stage = Math.min(2, Math.floor(f / 74));
  const steps = Math.round(interpolate(f, [0, 222], [0, 28], { extrapolateRight: "clamp" }));
  const cap = rise(f, fps, 20, 12);
  const barW = interpolate(f, [8, 226], [0.02, 1], { extrapolateRight: "clamp", easing: Easing.out(Easing.quad) });
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center" }}>
      <div style={{ display: "flex", alignItems: "center", gap: 76 }}>
        <div
          style={{
            position: "relative",
            width: 600,
            height: 800,
            borderRadius: 18,
            overflow: "hidden",
            boxShadow: "0 40px 120px rgba(0,0,0,0.7), 0 0 0 1px rgba(255,255,255,0.08)",
          }}
        >
          {STEP_STAGES.map((src, i) => (
            <AbsoluteFill key={src} style={{ opacity: stage === i ? 1 : 0 }}>
              <KenBurns src={src} from={1.03} to={1.1} blurFrom={i === 0 ? 8 : i === 1 ? 3 : 0} />
            </AbsoluteFill>
          ))}
        </div>
        <div style={{ width: 560 }}>
          <div style={{ ...cap, fontFamily: FONT, fontSize: 74, fontWeight: 650, letterSpacing: -2.2, color: C.ink, lineHeight: 1.05 }}>
            From noise
            <br />
            to an image.
          </div>
          <div
            style={{
              marginTop: 36,
              fontFamily: FONT,
              fontSize: 30,
              color: C.dim,
              fontVariantNumeric: "tabular-nums",
            }}
          >
            step <span style={{ color: C.ink, fontSize: 46, fontWeight: 600 }}>{steps}</span>
            <span style={{ color: C.faint }}> / 28</span>
          </div>
          <div
            style={{
              marginTop: 18,
              width: 460,
              height: 6,
              borderRadius: 3,
              background: "rgba(255,255,255,0.09)",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                width: `${barW * 100}%`,
                height: "100%",
                background: `linear-gradient(90deg, ${C.blue}, ${C.violet})`,
                boxShadow: "0 0 18px rgba(90,169,255,0.6)",
              }}
            />
          </div>
          <div style={{ ...rise(f, fps, 150, 10), marginTop: 44, fontFamily: FONT, fontSize: 25, color: C.faint, lineHeight: 1.6 }}>
             768 × 1024 · 5.8 s per step
            <br />
            Radeon RX 580, 8 GB
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------------------
const GALLERY = [
  { src: "wai_rooftop.png", label: "night city" },
  { src: "wai_umbrella.png", label: "rain, neon" },
  { src: "wai_scenery.png", label: "sea of clouds" },
];

const SceneGallery: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const title = rise(f, fps, 4, 12);
  const W = 440;
  const H = 620;
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center" }}>
      <div
        style={{
          ...title,
          position: "absolute",
          top: 78,
          fontFamily: FONT,
          fontSize: 30,
          color: C.dim,
          letterSpacing: 6,
          textTransform: "uppercase",
        }}
      >
        one prompt each
      </div>
      <div style={{ display: "flex", gap: 40, marginTop: 40 }}>
        {GALLERY.map((g, i) => {
          const at = 14 + i * 16;
          const reveal = clamp01((f - at) / 26);
          const shift = (1 - reveal) * 46;
          const zoom = 1.02 + 0.1 * clamp01((f - at) / 240);
          return (
            <div
              key={g.src}
              style={{
                position: "relative",
                width: W,
                height: H,
                borderRadius: 16,
                overflow: "hidden",
                clipPath: `inset(${(1 - reveal) * 100}% 0% 0% 0% round 16px)`,
                transform: `translateY(${shift}px)`,
                boxShadow: "0 30px 90px rgba(0,0,0,0.65), 0 0 0 1px rgba(255,255,255,0.08)",
              }}
            >
              <Img
                src={staticFile(g.src)}
                style={{
                  width: "100%",
                  height: "100%",
                  objectFit: "cover",
                  transform: `scale(${zoom}) translateX(${Math.sin((f + i * 40) / 90) * 6}px)`,
                }}
              />
              <div
                style={{
                  position: "absolute",
                  left: 0,
                  right: 0,
                  bottom: 0,
                  padding: "26px 22px 20px",
                  background: "linear-gradient(to top, rgba(4,5,10,0.85), rgba(4,5,10,0))",
                  fontFamily: FONT,
                  fontSize: 21,
                  color: C.dim,
                  letterSpacing: 1.6,
                  textTransform: "uppercase",
                  opacity: reveal,
                }}
              >
                {g.label}
              </div>
            </div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------------------
const SceneRun: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const card = rise(f, fps, 4, 16);
  const l1 = fadeIn(f, 20, 10);
  const l2 = fadeIn(f, 38, 10);
  const l3 = fadeIn(f, 56, 10);
  const end = rise(f, fps, 80, 14);
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center" }}>
      <div
        style={{
          ...card,
          width: 960,
          borderRadius: 16,
          background: "rgba(255,255,255,0.035)",
          border: "1px solid rgba(255,255,255,0.09)",
          padding: "32px 38px",
          fontFamily: 'ui-monospace, "SF Mono", "Cascadia Mono", Consolas, monospace',
          fontSize: 26,
          lineHeight: 1.9,
          color: C.ink,
          boxShadow: "0 30px 80px rgba(0,0,0,0.55)",
        }}
      >
        <div style={{ opacity: l1, color: C.faint }}># start the engine and the UI</div>
        <div style={{ opacity: l2 }}>
          <span style={{ color: C.blue }}>❯</span> sdvk-server.cmd
        </div>
        <div style={{ opacity: l3, color: C.dim }}>
          listening on <span style={{ color: C.ink }}>http://127.0.0.1:7500</span>
        </div>
      </div>
      <div style={{ ...end, marginTop: 84, textAlign: "center", fontFamily: FONT }}>
        <div
          style={{
            fontSize: 92,
            fontWeight: 700,
            letterSpacing: -4,
            background: `linear-gradient(94deg, ${C.ink} 34%, ${C.blue} 66%, ${C.violet} 94%)`,
            WebkitBackgroundClip: "text",
            WebkitTextFillColor: "transparent",
          }}
        >
          sdvk
        </div>
        <div style={{ marginTop: 8, fontSize: 25, color: C.dim }}>github.com/SegmentationFish/sdvk</div>
      </div>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------------------
export const Promo: React.FC = () => {
  const f = useCurrentFrame();
  const S = {
    intro: [0, 126],
    claim: [114, 300],
    ui: [288, 540],
    denoise: [524, 812],
    gallery: [794, 1004],
    run: [988, 1200],
  };
  const wrap = (w: number[], dy = 18) => ({
    opacity: vis(f, w[0], w[1]),
    transform: `translateY(${interpolate(f, w, [dy, -dy], { extrapolateLeft: "clamp", extrapolateRight: "clamp" })}px)`,
  });

  return (
    <AbsoluteFill style={{ background: C.bg }}>
      <Backdrop />
      <AbsoluteFill style={wrap(S.intro)}>
        <SceneIntro />
      </AbsoluteFill>
      <AbsoluteFill style={wrap(S.claim)}>
        <SceneClaim />
      </AbsoluteFill>
      <AbsoluteFill style={wrap(S.ui, 22)}>
        <SceneUI />
      </AbsoluteFill>
      <AbsoluteFill style={wrap(S.denoise)}>
        <SceneDenoise />
      </AbsoluteFill>
      <AbsoluteFill style={wrap(S.gallery)}>
        <SceneGallery />
      </AbsoluteFill>
      <AbsoluteFill style={{ opacity: vis(f, S.run[0], S.run[1]) }}>
        <SceneRun />
      </AbsoluteFill>
      <AbsoluteFill
        style={{
          background: C.bg,
          opacity: interpolate(f, [1172, 1199], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" }),
        }}
      />
    </AbsoluteFill>
  );
};
