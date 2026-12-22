"use client";
import { useEffect, useState } from "react";
import MeasureTool, { Measurement } from "@/components/MeasureTool";
import { API_URL } from "@/lib/api";
import { PROFILE_LABEL, SOURCE_LABEL, UNITS, UnitName, effectiveCalibration, fmtUm, plausible, umFromLine } from "@/lib/calibration";
import { idbGet } from "@/lib/imageDb";
import { useProject } from "@/lib/store";
import { MAGNIFICATIONS } from "@/lib/types";

type Cand = { x1: number; y1: number; x2: number; y2: number; length_px: number; polarity: string; confidence: number };
type Tab = "scalebar" | "reference" | "manual";

function Result({ um }: { um: number | null }) {
  if (um === null || !Number.isFinite(um)) return <span className="badge">enter the known length</span>;
  return (
    <span className={`badge ${plausible(um) ? "good" : "bad"}`}>
      {fmtUm(um)} µm/px{plausible(um) ? "" : "  – unusual value, check the length and unit"}
    </span>
  );
}

function LengthInput({ len, setLen, unit, setUnit, label }: {
  len: string; setLen: (v: string) => void; unit: UnitName; setUnit: (u: UnitName) => void; label: string;
}) {
  return (
    <div className="row" style={{ flexWrap: "wrap" }}>
      <span className="sub" style={{ margin: 0 }}>{label}</span>
      <input type="text" inputMode="decimal" value={len} onChange={(e) => setLen(e.target.value)} style={{ maxWidth: 110, flex: "none" }} />
      <select value={unit} onChange={(e) => setUnit(e.target.value as UnitName)}>
        {(Object.keys(UNITS) as UnitName[]).map((u) => <option key={u}>{u}</option>)}
      </select>
    </div>
  );
}

/* ---------------- Tab 1: scale bar inside the image ---------------- */
function ScaleBarTab() {
  const { images, updateImages, setProfile } = useProject();
  const [imgId, setImgId] = useState("");
  const [blob, setBlob] = useState<Blob | null>(null);
  const [m, setM] = useState<Measurement | null>(null);
  const [len, setLen] = useState("100");
  const [unit, setUnit] = useState<UnitName>("µm");
  const [cands, setCands] = useState<Cand[]>([]);
  const [sug, setSug] = useState<Cand | null>(null);
  const [msg, setMsg] = useState("");

  useEffect(() => {
    setBlob(null); setCands([]); setSug(null); setMsg(""); setM(null);
    if (imgId) idbGet<Blob>("images", imgId).then((b) => setBlob(b ?? null)).catch(() => {});
  }, [imgId]);

  const img = images.find((i) => i.id === imgId);
  const um = m && Number(len) > 0 ? umFromLine(m.pixels, Number(len), unit) : null;
  const valid = um !== null && Number.isFinite(um);

  async function detect() {
    if (!blob) return;
    setMsg("Detecting…");
    try {
      const fd = new FormData();
      fd.append("file", blob, img?.fileName ?? "image");
      const res = await fetch(`${API_URL}/calibration/detect-scale-bar`, { method: "POST", body: fd });
      if (!res.ok) throw new Error(await res.text());
      const j = await res.json();
      setCands(j.candidates);
      setSug(j.candidates[0] ?? null);
      setMsg(j.candidates.length
        ? "Candidate(s) found. Check the dashed line, click “Use detected bar”, then enter the label value."
        : "No scale bar found. Click the two ends of the bar manually.");
    } catch {
      setMsg("Detection failed. Is the backend running? You can still measure manually.");
    }
  }

  if (!images.length) return <div className="card pending">Upload images first (Step 2).</div>;
  return (
    <div className="card">
      <div className="row" style={{ flexWrap: "wrap" }}>
        <select value={imgId} onChange={(e) => setImgId(e.target.value)} style={{ maxWidth: 360 }}>
          <option value="">Select an image with a scale bar…</option>
          {images.map((i) => <option key={i.id} value={i.id}>{i.fileName}</option>)}
        </select>
        <button disabled={!blob} onClick={detect}>Auto-detect scale bar</button>
      </div>
      {msg && <div className="sub" style={{ fontSize: 13 }}>{msg}</div>}
      {cands.length > 1 && (
        <div className="row" style={{ flexWrap: "wrap" }}>
          {cands.map((c, i) => (
            <button key={i} className="ghost" style={{ color: "var(--text)" }} onClick={() => setSug(c)}>
              Candidate {i + 1}: {c.length_px}px ({c.polarity}, {Math.round(c.confidence * 100)}%)
            </button>
          ))}
        </div>
      )}
      <MeasureTool source={blob} suggestion={sug} onMeasure={setM} />
      <div style={{ marginTop: 12 }}>
        <LengthInput label="Scale bar label =" len={len} setLen={setLen} unit={unit} setUnit={setUnit} />
        <div className="row" style={{ flexWrap: "wrap" }}>
          <Result um={um} />
          <button disabled={!valid} onClick={() => updateImages([imgId], { umPerPx: um!, calSource: "scalebar" })}>
            Save to this image
          </button>
          <button
            disabled={!valid || !img?.magnification}
            title={img?.magnification ? "" : "Set a magnification for this image on the Upload page first"}
            onClick={() => setProfile(img!.magnification, { umPerPx: um!, source: "scalebar", refWidthPx: m?.origW, updatedAt: new Date().toISOString() })}
          >
            Also use for all {img?.magnification || "same-magnification"} images
          </button>
        </div>
      </div>
    </div>
  );
}

/* ---------------- Tab 2: reference image (stage micrometer) ---------------- */
function ReferenceTab() {
  const { setProfile } = useProject();
  const [file, setFile] = useState<File | null>(null);
  const [mag, setMag] = useState("");
  const [m, setM] = useState<Measurement | null>(null);
  const [len, setLen] = useState("100");
  const [unit, setUnit] = useState<UnitName>("µm");
  const [saved, setSaved] = useState("");

  const um = m && Number(len) > 0 ? umFromLine(m.pixels, Number(len), unit) : null;
  const valid = um !== null && Number.isFinite(um) && !!mag;

  return (
    <div className="card">
      <p className="sub" style={{ marginTop: 0 }}>
        Use an image of a stage micrometer / calibration slide taken at the <b>same magnification, camera and resolution</b> as your
        tissue images. Mark two lines of a known distance apart. The result becomes the pixel size for that magnification.
      </p>
      <div className="row" style={{ flexWrap: "wrap" }}>
        <input type="file" accept=".png,.jpg,.jpeg,.tif,.tiff,.webp,.bmp"
               onChange={(e) => { setFile(e.target.files?.[0] ?? null); setSaved(""); }} />
        <select value={mag} onChange={(e) => setMag(e.target.value)}>
          <option value="">Magnification…</option>
          {MAGNIFICATIONS.map((x) => <option key={x}>{x}</option>)}
        </select>
      </div>
      <MeasureTool source={file} onMeasure={setM} />
      <div style={{ marginTop: 12 }}>
        <LengthInput label="Known distance =" len={len} setLen={setLen} unit={unit} setUnit={setUnit} />
        <div className="row" style={{ flexWrap: "wrap" }}>
          <Result um={um} />
          <button
            disabled={!valid}
            onClick={() => {
              setProfile(mag, { umPerPx: um!, source: "reference", refWidthPx: m?.origW, updatedAt: new Date().toISOString() });
              setSaved(`Saved: ${mag} = ${fmtUm(um!)} µm/px`);
            }}
          >
            Save as {mag || "magnification"} profile
          </button>
          {saved && <span className="badge good">{saved}</span>}
        </div>
      </div>
    </div>
  );
}

/* ---------------- Tab 3: manual entry ---------------- */
function ManualRow({ mag }: { mag: string }) {
  const { profiles, setProfile, removeProfile } = useProject();
  const p = profiles[mag];
  const [v, setV] = useState(p ? String(p.umPerPx) : "");
  useEffect(() => { setV(p ? String(p.umPerPx) : ""); }, [p?.umPerPx]); // eslint-disable-line react-hooks/exhaustive-deps
  const n = Number(v);
  const valid = Number.isFinite(n) && n > 0;
  return (
    <tr>
      <td>{mag}</td>
      <td>
        <input type="text" inputMode="decimal" value={v} placeholder="e.g. 0.325" onChange={(e) => setV(e.target.value)} style={{ width: 110 }} /> µm/px
      </td>
      <td>{valid && !plausible(n) && <span className="badge bad">unusual</span>}</td>
      <td>
        <button disabled={!valid} onClick={() => setProfile(mag, { umPerPx: n, source: "manual", updatedAt: new Date().toISOString() })}>Save</button>{" "}
        {p && <button className="ghost" onClick={() => removeProfile(mag)}>Remove</button>}
      </td>
    </tr>
  );
}

function ManualTab() {
  return (
    <div className="card">
      <p className="sub" style={{ marginTop: 0 }}>
        If you already know the pixel size for each objective (from your microscope software), enter it here.
      </p>
      <table className="tbl small">
        <thead><tr><th>Magnification</th><th>Pixel size</th><th></th><th></th></tr></thead>
        <tbody>{MAGNIFICATIONS.map((m) => <ManualRow key={m} mag={m} />)}</tbody>
      </table>
    </div>
  );
}

/* ---------------- Status ---------------- */
function Status() {
  const { images, profiles, updateImages } = useProject();
  if (!images.length) return null;
  const rows = images.map((i) => ({ img: i, cal: effectiveCalibration(i, profiles) }));
  const ok = rows.filter((r) => r.cal.umPerPx).length;
  return (
    <div className="card" style={{ marginTop: 16 }}>
      <div className="row" style={{ justifyContent: "space-between" }}>
        <strong>Calibration status</strong>
        <span className={`badge ${ok === images.length ? "good" : "bad"}`}>
          {ok} / {images.length} images calibrated
        </span>
      </div>
      {ok < images.length && (
        <p className="sub" style={{ fontSize: 13 }}>
          Analysis is blocked for uncalibrated images. Calibrate them with a scale bar, or set a profile for their magnification
          (images also need a magnification on the Upload page).
        </p>
      )}
      <div style={{ overflowX: "auto" }}>
        <table className="tbl">
          <thead><tr><th>File</th><th>Mag.</th><th>µm / px</th><th>Source</th><th></th></tr></thead>
          <tbody>
            {rows.map(({ img, cal }) => (
              <tr key={img.id} className={cal.umPerPx ? "" : "incomplete"}>
                <td><div className="fname" title={img.fileName}>{img.fileName}</div></td>
                <td>{img.magnification || "–"}</td>
                <td>{cal.umPerPx ? fmtUm(cal.umPerPx) : "–"}</td>
                <td>
                  {SOURCE_LABEL[cal.source]}
                  {cal.warning && <div className="sub" style={{ margin: 0, fontSize: 11, color: "#e3c565" }}>{cal.warning}</div>}
                </td>
                <td>
                  {img.umPerPx ? (
                    <button className="ghost" onClick={() => updateImages([img.id], { umPerPx: undefined, calSource: undefined })}>
                      Clear own
                    </button>
                  ) : null}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function CalibrationPage() {
  const { ready, profiles, removeProfile } = useProject();
  const [tab, setTab] = useState<Tab>("scalebar");
  if (!ready) return null;
  const profileEntries = Object.entries(profiles);

  return (
    <>
      <h1>Calibration</h1>
      <p className="sub">
        Every measurement (area, density) depends on µm per pixel. Use the scale bar in the image, or a reference image at the same
        magnification when an image has no scale bar.
      </p>

      {profileEntries.length > 0 && (
        <div className="card" style={{ marginBottom: 16 }}>
          <strong>Magnification profiles</strong>
          <div className="row" style={{ flexWrap: "wrap", marginTop: 8 }}>
            {profileEntries.map(([mag, p]) => (
              <span key={mag} className="badge" style={{ fontSize: 13, padding: "4px 10px" }}>
                {mag}: {fmtUm(p.umPerPx)} µm/px · {PROFILE_LABEL[p.source]}{" "}
                <a href="#" onClick={(e) => { e.preventDefault(); removeProfile(mag); }} style={{ color: "var(--danger)", textDecoration: "none" }}>✕</a>
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="tabs">
        {([["scalebar", "Scale bar in image"], ["reference", "Reference image"], ["manual", "Manual entry"]] as [Tab, string][]).map(([k, label]) => (
          <button key={k} className={`tab ${tab === k ? "on" : ""}`} onClick={() => setTab(k)}>{label}</button>
        ))}
      </div>
      {tab === "scalebar" && <ScaleBarTab />}
      {tab === "reference" && <ReferenceTab />}
      {tab === "manual" && <ManualTab />}
      <Status />
    </>
  );
}
