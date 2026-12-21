"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import { API_URL } from "@/lib/api";
import type { Nucleus } from "@/lib/types";

export type Mode = "inspect" | "delete" | "add" | "label" | "draw";
export type OutlineStyle = { stroke: string; width?: number; dash?: string };
/** Extra shapes drawn over the image (ROIs, layers, vacuoles ...), in ORIGINAL image pixels. */
export type Overlay = {
  points: [number, number][]; stroke: string; fill?: string; width?: number; dash?: string;
  closed?: boolean;                      // default true; false = open polyline (a polygon being drawn)
  vertices?: boolean; label?: string;
};
const BROWSER_TYPES = ["image/png", "image/jpeg", "image/webp", "image/bmp"];

/** Image with nuclear outlines on top. Clicks are reported in ORIGINAL image
 *  pixels (TIFFs are previewed by the backend, downscaled). Colours:
 *  green = automatic, blue = added by hand, red dashed = deleted (override with `colorOf`). */
export default function NucleiCanvas({
  source, nuclei, showDeleted, mode, busy, onPoint, colorOf, legend, overlays,
}: {
  source: Blob | null;
  nuclei: Nucleus[];
  showDeleted: boolean;
  mode: Mode;
  busy: boolean;
  onPoint: (x: number, y: number) => void;
  colorOf?: (n: Nucleus) => OutlineStyle;      // custom outline colours (Step 6 colours by class)
  legend?: React.ReactNode;                    // replaces the default legend
  overlays?: Overlay[];                        // drawn on top of the nuclei
}) {
  const [url, setUrl] = useState<string | null>(null);
  const [orig, setOrig] = useState<{ w: number; h: number } | null>(null);
  const [prev, setPrev] = useState<{ w: number; h: number } | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [showOutlines, setShowOutlines] = useState(true);
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    setPrev(null); setOrig(null); setErr(null); setUrl(null);
    if (!source) return;
    let alive = true;
    let objectUrl: string | null = null;
    (async () => {
      try {
        if (BROWSER_TYPES.includes(source.type)) {
          objectUrl = URL.createObjectURL(source);
          if (alive) setUrl(objectUrl);
        } else {
          setLoading(true);
          const fd = new FormData();
          fd.append("file", source, (source as File).name ?? "image");
          fd.append("max_size", "2400");
          const res = await fetch(`${API_URL}/images/preview`, { method: "POST", body: fd });
          if (!res.ok) throw new Error(await res.text());
          const ow = Number(res.headers.get("X-Original-Width"));
          const oh = Number(res.headers.get("X-Original-Height"));
          objectUrl = URL.createObjectURL(await res.blob());
          if (alive) { setOrig({ w: ow, h: oh }); setUrl(objectUrl); }
        }
      } catch {
        if (alive) setErr("Could not load a preview. TIFF files need the backend to be running.");
      } finally {
        if (alive) setLoading(false);
      }
    })();
    return () => { alive = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [source]);

  const kx = prev ? (orig?.w ?? prev.w) / prev.w : 1;
  const ky = prev ? (orig?.h ?? prev.h) / prev.h : 1;

  const shapes = useMemo(
    () =>
      nuclei
        .filter((n) => showDeleted || !n.deleted)
        .map((n) => ({
          id: n.id,
          style: colorOf
            ? colorOf(n)
            : { stroke: n.deleted ? "#e5646b" : n.source === "manual" ? "#58a6ff" : "#3fb950", dash: n.deleted ? "3 2" : undefined },
          pts: n.contour.map(([x, y]) => `${(x / kx).toFixed(1)},${(y / ky).toFixed(1)}`).join(" "),
        })),
    [nuclei, showDeleted, kx, ky, colorOf],
  );

  const overlayShapes = useMemo(
    () => (overlays ?? []).map((o) => ({
      ...o, pts: o.points.map(([x, y]) => [x / kx, y / ky] as [number, number]),
    })),
    [overlays, kx, ky],
  );

  function handleClick(e: React.MouseEvent<SVGSVGElement>) {
    if (!prev || !svgRef.current || mode === "inspect" || busy) return;
    const r = svgRef.current.getBoundingClientRect();
    onPoint(((e.clientX - r.left) / r.width) * prev.w * kx, ((e.clientY - r.top) / r.height) * prev.h * ky);
  }

  if (!source) return <div className="card pending">Select an image.</div>;
  return (
    <div>
      <div className="row" style={{ flexWrap: "wrap" }}>
        <span className="sub" style={{ margin: 0 }}>Zoom</span>
        <input type="range" min={1} max={6} step={0.5} value={zoom} onChange={(e) => setZoom(Number(e.target.value))} />
        <span className="badge">{zoom}×</span>
        <label className="chk"><input type="checkbox" checked={showOutlines} onChange={(e) => setShowOutlines(e.target.checked)} /> outlines</label>
        {legend ?? (
          <>
            <span className="legend"><i style={{ background: "#3fb950" }} /> automatic</span>
            <span className="legend"><i style={{ background: "#58a6ff" }} /> added</span>
            {showDeleted && <span className="legend"><i style={{ background: "#e5646b" }} /> deleted</span>}
          </>
        )}
      </div>
      {loading && <div className="sub">Loading preview…</div>}
      {err && <div className="card warn">{err}</div>}
      {url && (
        <div className="measure tall">
          <div style={{ width: `${zoom * 100}%`, position: "relative" }}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={url} alt="" draggable={false} style={{ width: "100%", display: "block" }}
              onLoad={(e) => setPrev({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
            />
            {prev && (
              <svg
                ref={svgRef}
                viewBox={`0 0 ${prev.w} ${prev.h}`}
                preserveAspectRatio="none"
                style={{
                  position: "absolute", inset: 0, width: "100%", height: "100%",
                  cursor: busy ? "progress" : mode === "inspect" ? "default" : mode === "add" || mode === "draw" ? "crosshair" : "pointer",
                }}
                onClick={handleClick}
              >
                {showOutlines && shapes.map((s) => (
                  <polygon
                    key={s.id} points={s.pts} fill="none" strokeLinejoin="round"
                    stroke={s.style.stroke}
                    strokeWidth={s.style.width ?? 1.5} strokeDasharray={s.style.dash}
                    vectorEffect="non-scaling-stroke"
                  />
                ))}
                {overlayShapes.map((o, i) => {
                  const str = o.pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
                  const common = {
                    stroke: o.stroke, strokeWidth: o.width ?? 2, strokeDasharray: o.dash, strokeLinejoin: "round" as const,
                    vectorEffect: "non-scaling-stroke" as const, style: { pointerEvents: "none" as const },
                  };
                  return (
                    <g key={`o${i}`}>
                      {o.closed === false
                        ? <polyline points={str} fill="none" {...common} />
                        : <polygon points={str} fill={o.fill ?? "none"} {...common} />}
                      {o.vertices && o.pts.map(([x, y], j) => <circle key={j} cx={x} cy={y} r={3} fill={o.stroke} style={{ pointerEvents: "none" }} />)}
                      {o.label && o.pts[0] && (
                        <text x={o.pts[0][0] + 4} y={o.pts[0][1] < 20 ? o.pts[0][1] + 16 : o.pts[0][1] - 5} fontSize={13} fill={o.stroke} stroke="#000" strokeWidth={0.4}
                              style={{ pointerEvents: "none" }}>{o.label}</text>
                      )}
                    </g>
                  );
                })}
              </svg>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
