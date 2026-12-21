"use client";
import { useEffect, useRef, useState } from "react";
import { API_URL } from "@/lib/api";

export type Measurement = { pixels: number; origW: number; origH: number };
type Pt = { x: number; y: number };
type Line = { x1: number; y1: number; x2: number; y2: number };
const BROWSER_TYPES = ["image/png", "image/jpeg", "image/webp", "image/bmp"];

/** Shows an image, lets the user click two points and reports the distance in
 *  ORIGINAL image pixels (TIFFs are previewed by the backend, downscaled). */
export default function MeasureTool({
  source,
  suggestion,
  onMeasure,
}: {
  source: Blob | null;
  suggestion?: Line | null;
  onMeasure: (m: Measurement | null) => void;
}) {
  const [url, setUrl] = useState<string | null>(null);
  const [orig, setOrig] = useState<{ w: number; h: number } | null>(null); // set when backend preview is used
  const [prev, setPrev] = useState<{ w: number; h: number } | null>(null); // size of the displayed image
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [pts, setPts] = useState<Pt[]>([]);
  const [zoom, setZoom] = useState(1);
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    setPts([]); setPrev(null); setOrig(null); setErr(null); setUrl(null);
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

  const origW = prev ? orig?.w ?? prev.w : 0;
  const origH = prev ? orig?.h ?? prev.h : 0;
  const kx = prev ? origW / prev.w : 1;
  const ky = prev ? origH / prev.h : 1;
  const pixels = pts.length === 2 ? Math.hypot((pts[1].x - pts[0].x) * kx, (pts[1].y - pts[0].y) * ky) : null;

  useEffect(() => {
    onMeasure(pixels && pixels > 0 ? { pixels, origW, origH } : null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pixels, origW, origH]);

  function handleClick(e: React.MouseEvent<SVGSVGElement>) {
    if (!prev || !svgRef.current) return;
    const r = svgRef.current.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * prev.w;
    const y = ((e.clientY - r.top) / r.height) * prev.h;
    setPts((p) => (p.length >= 2 ? [{ x, y }] : [...p, { x, y }]));
  }

  function useSuggestion() {
    if (!suggestion || !prev) return;
    setPts([
      { x: suggestion.x1 / kx, y: suggestion.y1 / ky },
      { x: suggestion.x2 / kx, y: suggestion.y2 / ky },
    ]);
  }

  if (!source) return <div className="card pending">Select an image to start measuring.</div>;

  const r = prev ? Math.max(2, prev.w / 300) : 3;
  return (
    <div>
      <div className="row" style={{ flexWrap: "wrap" }}>
        <span className="sub" style={{ margin: 0 }}>Zoom</span>
        <input type="range" min={1} max={6} step={0.5} value={zoom} onChange={(e) => setZoom(Number(e.target.value))} />
        <span className="badge">{zoom}×</span>
        <button className="ghost" style={{ color: "var(--text)" }} onClick={() => setPts([])}>Reset line</button>
        {suggestion && prev && <button onClick={useSuggestion}>Use detected bar</button>}
        <span className="badge">{pixels ? `${pixels.toFixed(1)} px` : "click 2 points"}</span>
      </div>
      {loading && <div className="sub">Loading preview…</div>}
      {err && <div className="card warn">{err}</div>}
      {url && (
        <div className="measure">
          <div style={{ width: `${zoom * 100}%`, position: "relative" }}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={url}
              alt=""
              draggable={false}
              style={{ width: "100%", display: "block" }}
              onLoad={(e) => setPrev({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
            />
            {prev && (
              <svg
                ref={svgRef}
                viewBox={`0 0 ${prev.w} ${prev.h}`}
                preserveAspectRatio="none"
                style={{ position: "absolute", inset: 0, width: "100%", height: "100%", cursor: "crosshair" }}
                onClick={handleClick}
              >
                {suggestion && pts.length < 2 && (
                  <line x1={suggestion.x1 / kx} y1={suggestion.y1 / ky} x2={suggestion.x2 / kx} y2={suggestion.y2 / ky}
                        stroke="#e3c565" strokeWidth={2} strokeDasharray="6 4" vectorEffect="non-scaling-stroke" />
                )}
                {pts.length === 2 && (
                  <line x1={pts[0].x} y1={pts[0].y} x2={pts[1].x} y2={pts[1].y}
                        stroke="#3fb6a8" strokeWidth={2} vectorEffect="non-scaling-stroke" />
                )}
                {pts.map((p, i) => <circle key={i} cx={p.x} cy={p.y} r={r} fill="#3fb6a8" />)}
              </svg>
            )}
          </div>
        </div>
      )}
      <div className="sub" style={{ fontSize: 12, marginTop: 8 }}>
        Click both ends of the scale bar (or the known distance). Zoom in for accuracy; a third click starts a new line.
      </div>
    </div>
  );
}
