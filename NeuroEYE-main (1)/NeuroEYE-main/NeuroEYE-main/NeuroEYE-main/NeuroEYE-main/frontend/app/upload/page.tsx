"use client";
import { useMemo, useRef, useState } from "react";
import Thumb from "@/components/Thumb";
import { ingestFile } from "@/lib/imageIngest";
import { useProject } from "@/lib/store";
import { MAGNIFICATIONS, REGIONS, isComplete } from "@/lib/types";

const ACCEPT = /\.(png|jpe?g|tiff?|webp|bmp)$/i;

export default function UploadPage() {
  const { ready, groups, images, addImages, updateImages, removeImages } = useProject();
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [notes, setNotes] = useState<string[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const [bulk, setBulk] = useState({ groupId: "", animalId: "", region: "", magnification: "" });
  const inputRef = useRef<HTMLInputElement>(null);

  const summary = useMemo(() => {
    const rows = groups.map((g) => {
      const imgs = images.filter((i) => i.groupId === g.id);
      const animals = new Set(imgs.map((i) => i.animalId.trim()).filter(Boolean));
      return { id: g.id, name: g.name, images: imgs.length, animals: animals.size };
    });
    const unassigned = images.filter((i) => !i.groupId).length;
    const incomplete = images.filter((i) => !isComplete(i)).length;
    return { rows, unassigned, incomplete };
  }, [groups, images]);

  if (!ready) return null;

  async function handleFiles(files: FileList | File[]) {
    const all = Array.from(files);
    const list = all.filter((f) => ACCEPT.test(f.name));
    const messages: string[] = [];
    const skippedType = all.length - list.length;
    if (skippedType) messages.push(`${skippedType} file(s) skipped: only PNG, JPG, TIFF, WebP and BMP are supported.`);

    const known = new Set(images.map((i) => `${i.fileName}|${i.sizeBytes}`));
    const fresh = list.filter((f) => {
      const dup = known.has(`${f.name}|${f.size}`);
      if (dup) messages.push(`${f.name}: already added, skipped.`);
      return !dup;
    });

    const recs = [];
    setProgress({ done: 0, total: fresh.length });
    for (let i = 0; i < fresh.length; i++) {
      try {
        const rec = await ingestFile(fresh[i]);
        if (!rec.widthPx) messages.push(`${rec.fileName}: added without preview (backend offline or unreadable).`);
        recs.push(rec);
      } catch (e) {
        messages.push(`${fresh[i].name}: could not be stored (${e instanceof Error ? e.message : "storage error"}).`);
      }
      setProgress({ done: i + 1, total: fresh.length });
    }
    addImages(recs);
    setNotes(messages);
    setProgress(null);
  }

  const toggle = (id: string) =>
    setSelected((s) => {
      const n = new Set(s);
      n.has(id) ? n.delete(id) : n.add(id);
      return n;
    });
  const allSelected = images.length > 0 && selected.size === images.length;

  function applyBulk() {
    const patch: Record<string, string> = {};
    (Object.keys(bulk) as (keyof typeof bulk)[]).forEach((k) => {
      if (bulk[k].trim()) patch[k] = bulk[k].trim();
    });
    if (Object.keys(patch).length) updateImages(Array.from(selected), patch);
  }

  return (
    <>
      <h1>Image Upload</h1>
      <p className="sub">
        Add H&amp;E images, then tag each with group, animal ID, brain region and magnification.
        Images stay in this browser; nothing is uploaded to a server until analysis.
      </p>

      <div
        className={`dropzone ${dragOver ? "over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => { e.preventDefault(); setDragOver(false); handleFiles(e.dataTransfer.files); }}
        onClick={() => inputRef.current?.click()}
      >
        <input
          ref={inputRef}
          type="file"
          multiple
          hidden
          accept=".png,.jpg,.jpeg,.tif,.tiff,.webp,.bmp"
          onChange={(e) => { if (e.target.files) handleFiles(e.target.files); e.target.value = ""; }}
        />
        <strong>Drop images here or click to browse</strong>
        <div className="sub" style={{ margin: 0 }}>PNG · JPG · TIFF · WebP · BMP</div>
        {progress && <div className="badge">Processing {progress.done} / {progress.total}…</div>}
      </div>

      {notes.length > 0 && (
        <div className="card warn" style={{ marginTop: 12 }}>
          {notes.map((n, i) => <div key={i}>{n}</div>)}
        </div>
      )}

      {images.length > 0 && (
        <>
          <div className="card" style={{ marginTop: 16 }}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <strong>{images.length} image(s)</strong>
              <span className={`badge ${summary.incomplete ? "bad" : "good"}`}>
                {summary.incomplete ? `${summary.incomplete} need metadata` : "all images tagged"}
              </span>
            </div>
            <table className="tbl small">
              <thead><tr><th>Group</th><th>Images</th><th>Animals (n)</th></tr></thead>
              <tbody>
                {summary.rows.map((r) => (
                  <tr key={r.id}><td>{r.name}</td><td>{r.images}</td><td>{r.animals}</td></tr>
                ))}
                {summary.unassigned > 0 && (
                  <tr><td><em>Unassigned</em></td><td>{summary.unassigned}</td><td>–</td></tr>
                )}
              </tbody>
            </table>
            <p className="sub" style={{ margin: "8px 0 0", fontSize: 12 }}>
              Statistics later use the <b>animal</b> as n, so aim for at least 3 animals per group.
            </p>
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <strong>Bulk edit</strong>
            <span className="sub" style={{ marginLeft: 8 }}>{selected.size} selected. Only filled fields are applied.</span>
            <div className="row" style={{ marginTop: 10, flexWrap: "wrap" }}>
              <select value={bulk.groupId} onChange={(e) => setBulk({ ...bulk, groupId: e.target.value })}>
                <option value="">Group…</option>
                {groups.map((g) => <option key={g.id} value={g.id}>{g.name}</option>)}
              </select>
              <input type="text" placeholder="Animal ID" value={bulk.animalId}
                     onChange={(e) => setBulk({ ...bulk, animalId: e.target.value })} style={{ maxWidth: 140 }} />
              <select value={bulk.region} onChange={(e) => setBulk({ ...bulk, region: e.target.value })}>
                <option value="">Region…</option>
                {REGIONS.map((r) => <option key={r}>{r}</option>)}
              </select>
              <select value={bulk.magnification} onChange={(e) => setBulk({ ...bulk, magnification: e.target.value })}>
                <option value="">Magnification…</option>
                {MAGNIFICATIONS.map((m) => <option key={m}>{m}</option>)}
              </select>
              <button disabled={!selected.size} onClick={applyBulk}>Apply to selected</button>
              <button className="ghost" disabled={!selected.size}
                      onClick={() => { removeImages(Array.from(selected)); setSelected(new Set()); }}>
                Delete selected
              </button>
            </div>
          </div>

          <div style={{ overflowX: "auto", marginTop: 16 }}>
            <table className="tbl">
              <thead>
                <tr>
                  <th><input type="checkbox" checked={allSelected}
                             onChange={() => setSelected(allSelected ? new Set() : new Set(images.map((i) => i.id)))} /></th>
                  <th>Preview</th><th>File</th><th>Group</th><th>Animal ID</th><th>Region</th><th>Mag.</th><th></th>
                </tr>
              </thead>
              <tbody>
                {images.map((img) => (
                  <tr key={img.id} className={isComplete(img) ? "" : "incomplete"}>
                    <td><input type="checkbox" checked={selected.has(img.id)} onChange={() => toggle(img.id)} /></td>
                    <td><Thumb id={img.id} /></td>
                    <td>
                      <div className="fname" title={img.fileName}>{img.fileName}</div>
                      <div className="sub" style={{ margin: 0, fontSize: 12 }}>
                        {img.widthPx ? `${img.widthPx}×${img.heightPx}px · ` : ""}{(img.sizeBytes / 1048576).toFixed(1)} MB
                      </div>
                    </td>
                    <td>
                      <select value={img.groupId} onChange={(e) => updateImages([img.id], { groupId: e.target.value })}>
                        <option value="">Select…</option>
                        {groups.map((g) => <option key={g.id} value={g.id}>{g.name}</option>)}
                      </select>
                    </td>
                    <td>
                      <input type="text" value={img.animalId} placeholder="e.g. A12" style={{ width: 90 }}
                             onChange={(e) => updateImages([img.id], { animalId: e.target.value })} />
                    </td>
                    <td>
                      <select value={img.region} onChange={(e) => updateImages([img.id], { region: e.target.value })}>
                        <option value="">Select…</option>
                        {REGIONS.map((r) => <option key={r}>{r}</option>)}
                      </select>
                    </td>
                    <td>
                      <select value={img.magnification} onChange={(e) => updateImages([img.id], { magnification: e.target.value })}>
                        <option value="">Select…</option>
                        {MAGNIFICATIONS.map((m) => <option key={m}>{m}</option>)}
                      </select>
                    </td>
                    <td><button className="ghost" onClick={() => removeImages([img.id])}>✕</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}
