import { API_URL } from "./api";
import { idbPut } from "./imageDb";
import type { ImageRecord } from "./types";

const BROWSER_TYPES = ["image/png", "image/jpeg", "image/webp", "image/bmp"];
type Info = { width: number; height: number; thumb: Blob | null };

// PNG/JPEG/WebP/BMP: read size and build the thumbnail directly in the browser.
async function browserInspect(file: File): Promise<Info> {
  const bmp = await createImageBitmap(file);
  const scale = Math.min(1, 256 / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(bmp.width * scale));
  c.height = Math.max(1, Math.round(bmp.height * scale));
  c.getContext("2d")!.drawImage(bmp, 0, 0, c.width, c.height);
  const thumb = await new Promise<Blob | null>((r) => c.toBlob(r, "image/png"));
  const info = { width: bmp.width, height: bmp.height, thumb };
  bmp.close();
  return info;
}

// TIFF and anything else browsers cannot display: ask the Python backend.
async function serverInspect(file: File): Promise<Info> {
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch(`${API_URL}/images/inspect`, { method: "POST", body: fd });
  if (!res.ok) throw new Error(await res.text());
  const j = await res.json();
  const thumb = await (await fetch(j.thumbnail)).blob();
  return { width: j.width, height: j.height, thumb };
}

export async function ingestFile(file: File): Promise<ImageRecord> {
  const id = crypto.randomUUID();
  let info: Info = { width: 0, height: 0, thumb: null };
  try {
    info = BROWSER_TYPES.includes(file.type) ? await browserInspect(file) : await serverInspect(file);
  } catch {
    // Backend offline or file unreadable: keep the file, just without a preview.
  }
  await idbPut("images", id, file);
  if (info.thumb) await idbPut("thumbs", id, info.thumb);
  return {
    id,
    fileName: file.name,
    sizeBytes: file.size,
    widthPx: info.width,
    heightPx: info.height,
    groupId: "",
    animalId: "",
    region: "",
    magnification: "",
    addedAt: new Date().toISOString(),
  };
}
