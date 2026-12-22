"use client";
import { useEffect, useState } from "react";
import { idbGet } from "@/lib/imageDb";

export default function Thumb({ id }: { id: string }) {
  const [url, setUrl] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    let objectUrl: string | null = null;
    idbGet<Blob>("thumbs", id)
      .then((blob) => {
        if (blob && alive) {
          objectUrl = URL.createObjectURL(blob);
          setUrl(objectUrl);
        }
      })
      .catch(() => {});
    return () => {
      alive = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [id]);

  // eslint-disable-next-line @next/next/no-img-element
  return url ? <img className="thumb" src={url} alt="" /> : <div className="thumb empty">no preview</div>;
}
