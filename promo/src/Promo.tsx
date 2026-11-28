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
  bg: "#05060A",
  ink: "#F4F7FF",
  dim: "#98A1B6",
  faint: "#4A5268",
  blue: "#5AA9FF",
  violet: "#8B7CFF",
};

const FONT =
  '-apple-system, "SF Pro Display", "Segoe UI Variable Display", "Segoe UI", Inter, Helvetica, Arial, sans-serif';

const ease = Easing.bezier(0.22, 0.09, 0.22, 1);

const fadeIn = (f: number, start: number, dur = 14) =>
  interpolate(f, [start, start + dur], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });

const vis = (f: number, start: number, end: number) =>
  Math.min(
    fadeIn(f, start, 16),
    interpolate(f, [end - 18, end], [1, 0], { extrapolateLeft: "clamp", extrapolateRight: "clamp" }),
  );

const rise = (f: number, fps: number, delay: number, dist = 24) => {
  const s = spring({ frame: f - delay, fps, config: { damping: 200, mass: 0.6 } });
  return {
    opacity: interpolate(s, [0, 1], [0, 1]),
    transform: `translateY(${interpolate(s, [0, 1], [dist, 0])}px)`,
  } as React.CSSProperties;
};

// ---------------------------------------------------------------------------
const Backdrop: React.FC = () => {
  const f = useCurrentFrame();
  const t = f / 30;
  const x = 50 + 14 * Math.sin(t * 0.19);
  const y = 46 + 10 * Math.cos(t * 0.15);
  return (
    <AbsoluteFill style={{ background: C.bg }}>
      <AbsoluteFill
        style={{
          background: `radial-gradient(58% 52% at ${x}% ${y}%, rgba(90,169,255,0.15), rgba(5,6,10,0) 72%)`,
        }}
      />
      <AbsoluteFill
        style={{
          background: `radial-gradient(46% 42% at ${104 - x}% ${102 - y}%, rgba(139,124,255,0.11), rgba(5,6,10,0) 70%)`,
        }}
      />
      <div
        style={{
          position: "absolute",
          left: 0,
          right: 0,
          top: `${((f * 0.06) % 120) - 10}%`,
          height: 1,
          background:
            "linear-gradient(90deg, rgba(90,169,255,0) 0%, rgba(90,169,255,0.28) 45%, rgba(139,124,255,0.28) 55%, rgba(139,124,255,0) 100%)",
        }}
      />
    </AbsoluteFill>
  );
};

const Ring: React.FC<{ x: number; y: number; w: number; h: number; at: number; label?: string }> = ({
  x,
  y,
  w,
  h,
  at,
  label,
}) => {
  const f = useCurrentFrame();
  const o = fadeIn(f, at, 12) * (1 - fadeIn(f, at + 140, 18));
  const sc = interpolate(fadeIn(f, at, 16), [0, 1], [1.06, 1]);
  if (o <= 0.001) return null;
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
          border: "2px solid rgba(90,169,255,0.9)",
          boxShadow: "0 0 34px rgba(90,169,255,0.35), inset 0 0 22px rgba(90,169,255,0.10)",
          opacity: o,
          transform: `scale(${sc})`,
          transformOrigin: "center",
        }}
      />
      {label ? (
        <div
          style={{
            position: "absolute",
            left: x - 10,
            top: y - 42,
            fontFamily: FONT,
            fontSize: 19,
            letterSpacing: 1.8,
            textTransform: "uppercase",
            color: "#FFFFFF",
            background: "rgba(9,12,22,0.92)",
            border: "1px solid rgba(90,169,255,0.55)",
            borderRadius: 7,
            padding: "5px 11px",
            boxShadow: "0 6px 22px rgba(0,0,0,0.45)",
            opacity: o,
            whiteSpace: "nowrap",
          }}
        >
          {label}
        </div>
      ) : null}
    </>
  );
};

// ---------------------------------------------------------------------------
const SceneIntro: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const s = spring({ frame: f, fps, config: { damping: 200 } });
  const sub = rise(f, fps, 18, 14);
  const tag = rise(f, fps, 34, 10);
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center" }}>
      <div
        style={{
          fontFamily: FONT,
          fontSize: 210,
          fontWeight: 700,
          letterSpacing: interpolate(s, [0, 1], [12, -10]),
          background: `linear-gradient(94deg, ${C.ink} 34%, ${C.blue} 64%, ${C.violet} 92%)`,
          WebkitBackgroundClip: "text",
          WebkitTextFillColor: "transparent",
          opacity: interpolate(s, [0, 1], [0, 1]),
          transform: `translateY(${interpolate(s, [0, 1], [26, 0])}px)`,
        }}
      >
        sdvk
      </div>
      <div style={{ ...sub, marginTop: 12, fontFamily: FONT, fontSize: 38, color: C.dim, letterSpacing: 0.6 }}>
        image generation, on your own GPU
      </div>
      <div
        style={{
          ...tag,
          marginTop: 54,
          fontFamily: FONT,
          fontSize: 22,
          color: C.faint,
          letterSpacing: 3.2,
          textTransform: "uppercase",
        }}
      >
        Vulkan · Windows · AMD
      </div>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------------------
const SceneClaim: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const a = rise(f, fps, 8);
  const b = rise(f, fps, 34);
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center" }}>
      <div
        style={{
          ...a,
          fontFamily: FONT,
          fontSize: 104,
          fontWeight: 650,
          letterSpacing: -2.8,
          color: C.ink,
        }}
      >
        Stable Diffusion XL.
      </div>
      <div
        style={{
          ...b,
          marginTop: 26,
          fontFamily: FONT,
          fontSize: 104,
          fontWeight: 650,
          letterSpacing: -2.8,
          background: `linear-gradient(92deg, ${C.blue}, ${C.violet})`,
          WebkitBackgroundClip: "text",
          WebkitTextFillColor: "transparent",
        }}
      >
        No CUDA.
      </div>
      <div
        style={{
          ...rise(f, fps, 62, 12),
          marginTop: 44,
          fontFamily: FONT,
          fontSize: 28,
          color: C.faint,
          letterSpacing: 0.8,
        }}
      >
        a compute engine written from scratch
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
  const s = spring({ frame: f - 4, fps, config: { damping: 200, mass: 0.8 } });
  const scale = interpolate(s, [0, 1], [0.94, 1]);
  const drift = interpolate(f, [0, 220], [0, -18]);
  const cap = rise(f, fps, 10, 12);
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center" }}>
      <div style={{ ...cap, position: "absolute", top: 46, textAlign: "center" }}>
        <div style={{ fontFamily: FONT, fontSize: 34, color: C.ink, fontWeight: 600, letterSpacing: -0.4 }}>
          sdvk studio
        </div>
        <div style={{ fontFamily: FONT, fontSize: 22, color: C.dim, marginTop: 8, letterSpacing: 0.6 }}>
          a local web UI — one server, one browser tab
        </div>
      </div>
      <div
        style={{
          position: "relative",
          width: UI_W,
          height: UI_H,
          transform: `scale(${scale}) translateY(${drift}px)`,
          borderRadius: 18,
          overflow: "hidden",
          boxShadow: "0 40px 120px rgba(0,0,0,0.65), 0 0 0 1px rgba(255,255,255,0.08)",
        }}
      >
        <Img src={staticFile("ui.png")} style={{ width: UI_W, height: UI_H, display: "block" }} />
        <Ring x={0.113 * UI_W} y={0.157 * UI_H} w={0.152 * UI_W} h={0.026 * UI_H} at={326} label="model" />
        <Ring x={0.203 * UI_W} y={0.147 * UI_H} w={0.598 * UI_W} h={0.105 * UI_H} at={356} label="prompt" />
        <Ring x={0.2 * UI_W} y={0.885 * UI_H} w={0.065 * UI_W} h={0.032 * UI_H} at={396} label="generate" />
      </div>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------------------
const SceneResult: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const s = spring({ frame: f - 6, fps, config: { damping: 200, mass: 0.9 } });
  const reveal = interpolate(s, [0, 1], [0, 1]);
  const caption = rise(f, fps, 26, 12);
  const meta = rise(f, fps, 44, 10);
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center", flexDirection: "row", gap: 84 }}>
      <div style={{ position: "relative", height: 780, width: 585 }}>
        <div
          style={{
            width: "100%",
            height: "100%",
            borderRadius: 20,
            overflow: "hidden",
            boxShadow: "0 40px 110px rgba(0,0,0,0.6), 0 0 0 1px rgba(255,255,255,0.08)",
            transform: `scale(${interpolate(reveal, [0, 1], [0.96, 1])})`,
            opacity: reveal,
            clipPath: `inset(${interpolate(reveal, [0, 1], [12, 0])}% 0% 0% 0% round 20px)`,
          }}
        >
          <Img src={staticFile("char1.png")} style={{ width: "100%", height: "100%", objectFit: "cover" }} />
        </div>
      </div>
      <div style={{ width: 620 }}>
        <div
          style={{
            ...caption,
            fontFamily: FONT,
            fontSize: 76,
            fontWeight: 650,
            letterSpacing: -2.2,
            color: C.ink,
            lineHeight: 1.06,
          }}
        >
          A prompt.
          <br />
          An image.
        </div>
        <div
          style={{
            ...meta,
            marginTop: 34,
            fontFamily: FONT,
            fontSize: 27,
            color: C.dim,
            lineHeight: 1.55,
          }}
        >
          768 × 1024, 20 steps, Euler.
          <br />
          Under two minutes on a Radeon RX 580.
        </div>
      </div>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------------------
const SceneIP: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const s1 = spring({ frame: f - 4, fps, config: { damping: 200, mass: 0.9 } });
  const s2 = spring({ frame: f - 30, fps, config: { damping: 200, mass: 0.9 } });
  const cap = rise(f, fps, 52, 12);
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center" }}>
      <div style={{ display: "flex", gap: 56, alignItems: "center" }}>
        <div
          style={{
            height: 620,
            width: 465,
            borderRadius: 18,
            overflow: "hidden",
            opacity: interpolate(s1, [0, 1], [0, 1]),
            transform: `translateX(${interpolate(s1, [0, 1], [-40, 0])}px)`,
            boxShadow: "0 34px 90px rgba(0,0,0,0.6), 0 0 0 1px rgba(255,255,255,0.08)",
          }}
        >
          <Img src={staticFile("char1.png")} style={{ width: "100%", height: "100%", objectFit: "cover" }} />
        </div>
        <div
          style={{
            height: 620,
            width: 465,
            borderRadius: 18,
            overflow: "hidden",
            opacity: interpolate(s2, [0, 1], [0, 1]),
            transform: `translateX(${interpolate(s2, [0, 1], [40, 0])}px)`,
            boxShadow: "0 34px 90px rgba(0,0,0,0.6), 0 0 0 1px rgba(255,255,255,0.08)",
          }}
        >
          <Img src={staticFile("char2.png")} style={{ width: "100%", height: "100%", objectFit: "cover" }} />
        </div>
      </div>
      <div
        style={{
          ...cap,
          position: "absolute",
          bottom: 92,
          textAlign: "center",
          fontFamily: FONT,
          fontSize: 30,
          color: C.dim,
          letterSpacing: 0.4,
        }}
      >
        <span style={{ color: C.ink }}>same character</span> · new scene, new pose — IP-Adapter in the engine
      </div>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------------------
const SceneRun: React.FC = () => {
  const f = useCurrentFrame();
  const { fps } = useVideoConfig();
  const card = rise(f, fps, 4, 16);
  const line1 = fadeIn(f, 26, 10);
  const line2 = fadeIn(f, 46, 10);
  const line3 = fadeIn(f, 66, 10);
  const end = rise(f, fps, 96, 14);
  return (
    <AbsoluteFill style={{ alignItems: "center", justifyContent: "center" }}>
      <div
        style={{
          ...card,
          width: 980,
          borderRadius: 16,
          background: "rgba(255,255,255,0.035)",
          border: "1px solid rgba(255,255,255,0.09)",
          padding: "34px 40px",
          fontFamily: 'ui-monospace, "SF Mono", "Cascadia Mono", Consolas, monospace',
          fontSize: 27,
          lineHeight: 1.9,
          color: C.ink,
          boxShadow: "0 30px 80px rgba(0,0,0,0.5)",
        }}
      >
        <div style={{ opacity: line1, color: C.faint }}># start the engine and the UI</div>
        <div style={{ opacity: line2 }}>
          <span style={{ color: C.blue }}>❯</span> sdvk-server.cmd
        </div>
        <div style={{ opacity: line3, color: C.dim }}>
          listening on <span style={{ color: C.ink }}>http://127.0.0.1:7500</span>
        </div>
      </div>
      <div style={{ ...end, marginTop: 96, textAlign: "center", fontFamily: FONT }}>
        <div
          style={{
            fontSize: 96,
            fontWeight: 700,
            letterSpacing: -4,
            background: `linear-gradient(94deg, ${C.ink} 34%, ${C.blue} 66%, ${C.violet} 94%)`,
            WebkitBackgroundClip: "text",
            WebkitTextFillColor: "transparent",
          }}
        >
          sdvk
        </div>
        <div style={{ marginTop: 10, fontSize: 26, color: C.dim, letterSpacing: 0.6 }}>
          github.com/SegmentationFish/sdvk
        </div>
      </div>
    </AbsoluteFill>
  );
};

// ---------------------------------------------------------------------------
export const Promo: React.FC = () => {
  const f = useCurrentFrame();
  const A = { i: 0, o: 150 };
  const B = { i: 138, o: 312 };
  const U = { i: 300, o: 566 };
  const R = { i: 552, o: 742 };
  const P = { i: 728, o: 928 };
  const E = { i: 912, o: 1080 };

  const wrap = (s: number, e: number, dy = 18) => ({
    opacity: vis(f, s, e),
    transform: `translateY(${interpolate(f, [s, e], [dy, -dy])}px)`,
  });

  return (
    <AbsoluteFill style={{ background: C.bg }}>
      <Backdrop />
      <AbsoluteFill style={wrap(A.i, A.o)}>
        <SceneIntro />
      </AbsoluteFill>
      <AbsoluteFill style={wrap(B.i, B.o)}>
        <SceneClaim />
      </AbsoluteFill>
      <AbsoluteFill style={wrap(U.i, U.o, 24)}>
        <SceneUI />
      </AbsoluteFill>
      <AbsoluteFill style={wrap(R.i, R.o)}>
        <SceneResult />
      </AbsoluteFill>
      <AbsoluteFill style={wrap(P.i, P.o)}>
        <SceneIP />
      </AbsoluteFill>
      <AbsoluteFill style={{ opacity: vis(f, E.i, E.o) }}>
        <SceneRun />
      </AbsoluteFill>
      <AbsoluteFill
        style={{
          background: C.bg,
          opacity: interpolate(f, [1052, 1079], [0, 1], {
            extrapolateLeft: "clamp",
            extrapolateRight: "clamp",
          }),
        }}
      />
    </AbsoluteFill>
  );
};
