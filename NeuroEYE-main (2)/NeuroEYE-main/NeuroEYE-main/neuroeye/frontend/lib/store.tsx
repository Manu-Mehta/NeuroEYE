"use client";
import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { idbDelete } from "./imageDb";
import type { ImageRecord, MagProfile, StainRecord } from "./types";

// Groups are identified by a stable id; the name is only a label, so renaming
// a group never breaks data that is linked to it.
export type Group = { id: string; name: string };

type ProjectCtx = {
  ready: boolean;
  groups: Group[];
  images: ImageRecord[];
  profiles: Record<string, MagProfile>;
  stainResults: Record<string, StainRecord>;
  addGroup: () => void;
  renameGroup: (id: string, name: string) => void;
  removeGroup: (id: string) => void;
  addImages: (recs: ImageRecord[]) => void;
  updateImages: (ids: string[], patch: Partial<ImageRecord>) => void;
  removeImages: (ids: string[]) => void;
  setProfile: (mag: string, p: MagProfile) => void;
  removeProfile: (mag: string) => void;
  setStainResult: (imageId: string, r: StainRecord) => void;
  clearStainResults: () => void;
};

const KEY = "neuroeye.project.v1";
const DEFAULT_GROUPS: Group[] = [
  { id: "control", name: "Control" },
  { id: "test-1", name: "Test 1" },
  { id: "test-2", name: "Test 2" },
  { id: "test-3", name: "Test 3" },
];

const Ctx = createContext<ProjectCtx | null>(null);

export function ProjectProvider({ children }: { children: React.ReactNode }) {
  const [groups, setGroups] = useState<Group[]>(DEFAULT_GROUPS);
  const [images, setImages] = useState<ImageRecord[]>([]);
  const [profiles, setProfiles] = useState<Record<string, MagProfile>>({});
  const [stainResults, setStainResults] = useState<Record<string, StainRecord>>({});
  const [ready, setReady] = useState(false);

  useEffect(() => {
    try {
      const raw = localStorage.getItem(KEY);
      if (raw) {
        const p = JSON.parse(raw);
        setGroups(p.groups ?? DEFAULT_GROUPS);
        setImages(p.images ?? []);
        setProfiles(p.profiles ?? {});
        setStainResults(p.stainResults ?? {});
      }
    } catch {}
    setReady(true);
  }, []);

  useEffect(() => {
    if (!ready) return;
    try { localStorage.setItem(KEY, JSON.stringify({ groups, images, profiles, stainResults })); } catch {}
  }, [groups, images, profiles, stainResults, ready]);

  const addGroup = useCallback(() => {
    setGroups((g) => {
      let n = g.length;
      while (g.some((x) => x.id === `test-${n}`)) n++;
      return [...g, { id: `test-${n}`, name: `Test ${n}` }];
    });
  }, []);

  const renameGroup = useCallback((id: string, name: string) => {
    setGroups((g) => g.map((x) => (x.id === id ? { ...x, name } : x)));
  }, []);

  const removeGroup = useCallback((id: string) => {
    if (id === "control") return;
    setGroups((g) => g.filter((x) => x.id !== id));
    // images of a deleted group become "unassigned" instead of dangling
    setImages((imgs) => imgs.map((i) => (i.groupId === id ? { ...i, groupId: "" } : i)));
  }, []);

  const addImages = useCallback((recs: ImageRecord[]) => setImages((i) => [...i, ...recs]), []);

  const updateImages = useCallback((ids: string[], patch: Partial<ImageRecord>) => {
    const set = new Set(ids);
    setImages((imgs) => imgs.map((i) => (set.has(i.id) ? { ...i, ...patch } : i)));
  }, []);

  const removeImages = useCallback((ids: string[]) => {
    const set = new Set(ids);
    setImages((imgs) => imgs.filter((i) => !set.has(i.id)));
    setStainResults((r) => Object.fromEntries(Object.entries(r).filter(([k]) => !set.has(k))));
    ids.forEach((id) => {
      idbDelete("images", id).catch(() => {});
      idbDelete("thumbs", id).catch(() => {});
    });
  }, []);

  const setProfile = useCallback((mag: string, p: MagProfile) => setProfiles((x) => ({ ...x, [mag]: p })), []);
  const removeProfile = useCallback((mag: string) => {
    setProfiles((x) => {
      const n = { ...x };
      delete n[mag];
      return n;
    });
  }, []);

  const setStainResult = useCallback((imageId: string, r: StainRecord) => setStainResults((x) => ({ ...x, [imageId]: r })), []);
  const clearStainResults = useCallback(() => setStainResults({}), []);

  return (
    <Ctx.Provider
      value={{
        ready, groups, images, profiles, stainResults,
        addGroup, renameGroup, removeGroup,
        addImages, updateImages, removeImages,
        setProfile, removeProfile, setStainResult, clearStainResults,
      }}
    >
      {children}
    </Ctx.Provider>
  );
}

export function useProject() {
  const c = useContext(Ctx);
  if (!c) throw new Error("useProject must be used inside ProjectProvider");
  return c;
}
