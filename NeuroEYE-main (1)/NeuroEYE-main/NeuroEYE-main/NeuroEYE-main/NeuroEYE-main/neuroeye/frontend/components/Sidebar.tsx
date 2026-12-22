"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { checkHealth } from "@/lib/api";

export const NAV = [
  { href: "/setup", label: "1 · Project Setup" },
  { href: "/upload", label: "2 · Image Upload" },
  { href: "/calibration", label: "3 · Calibration" },
  { href: "/regions", label: "4 · Regions" },
  { href: "/analysis", label: "5 · Analysis" },
  { href: "/statistics", label: "6 · Statistics" },
  { href: "/graphs", label: "7 · Graphs" },
  { href: "/export", label: "8 · Export" },
];

export default function Sidebar() {
  const path = usePathname();
  const [online, setOnline] = useState<boolean | null>(null);

  useEffect(() => {
    checkHealth().then((h) => setOnline(!!h));
  }, []);

  return (
    <aside className="sidebar">
      <h2 className="brand">Neuro<span>EYE</span></h2>
      <div className="tag">H&amp;E module</div>
      {NAV.map((n) => (
        <Link key={n.href} href={n.href} className={`nav ${path === n.href ? "active" : ""}`}>
          {n.label}
        </Link>
      ))}
      <div className="status">
        <span className={`dot ${online === null ? "" : online ? "ok" : "bad"}`} />
        Backend: {online === null ? "checking…" : online ? "connected" : "offline"}
      </div>
    </aside>
  );
}
