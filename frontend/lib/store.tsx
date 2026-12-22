"use client";
import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { idbDelete } from "./imageDb";
import { DEFAULT_NEURON_RULES } from "./neurons";
import { DEFAULT_MORPH_PARAMS } from "./morphology";
import { DEFAULT_PYK_RULES } from "./pyknosis";
import { DEFAULT_SEG_PARAMS } from "./segmentation";
import type {
  ClassifierReport, ImageRecord, MagProfile, MorphParams, NeuronMethod, NeuronRules, ParamSet, PipelineRun, PyknosisRules, Roi, RoiResultSet, SegParams, SegSummary, StainRecord,
} from "./types";

// Groups are identified by a stable id; the name is only a label, so renaming
// a group never breaks data that is linked to it.
export type Group = { id: string; name: string };

type ProjectCtx = {
  ready: boolean;
  groups: Group[];
  images: ImageRecord[];
  profiles: Record<string, MagProfile>;
  stainResults: Record<string, StainRecord>;
  segParams: SegParams;
  segSummaries: Record<string, SegSummary>;
  neuronRules: NeuronRules;
  neuronMethod: NeuronMethod;
  classifierReport: ClassifierReport | null;
  pyknosisRules: PyknosisRules;
  morphParams: MorphParams;
  rois: Record<string, Roi[]>;
  roiResults: Record<string, RoiResultSet>;
  paramSets: ParamSet[];
  activeParamSetId: string;
  pipelineRuns: Record<string, PipelineRun>;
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
  setSegParams: (patch: Partial<SegParams>) => void;
  setSegSummary: (imageId: string, s: SegSummary) => void;
  clearSegSummaries: () => void;
  setNeuronRules: (patch: Partial<NeuronRules>) => void;
  setNeuronMethod: (m: NeuronMethod) => void;
  setClassifierReport: (r: ClassifierReport | null) => void;
  setPyknosisRules: (patch: Partial<PyknosisRules>) => void;
  setMorphParams: (patch: Partial<MorphParams>) => void;
  setImageRois: (imageId: string, rois: Roi[]) => void;
  setRoiResults: (imageId: string, r: RoiResultSet) => void;
  clearRoiResults: () => void;
  addParamSet: (s: ParamSet) => void;
  removeParamSet: (id: string) => void;
  setActiveParamSet: (id: string) => void;
  setPipelineRun: (imageId: string, r: PipelineRun) => void;
  clearPipelineRuns: () => void;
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
  const [segParams, setSegParamsState] = useState<SegParams>(DEFAULT_SEG_PARAMS);
  const [segSummaries, setSegSummaries] = useState<Record<string, SegSummary>>({});
  const [neuronRules, setNeuronRulesState] = useState<NeuronRules>(DEFAULT_NEURON_RULES);
  const [neuronMethod, setNeuronMethodState] = useState<NeuronMethod>("rules");
  const [classifierReport, setClassifierReportState] = useState<ClassifierReport | null>(null);
  const [pyknosisRules, setPyknosisRulesState] = useState<PyknosisRules>(DEFAULT_PYK_RULES);
  const [morphParams, setMorphParamsState] = useState<MorphParams>(DEFAULT_MORPH_PARAMS);
  const [rois, setRois] = useState<Record<string, Roi[]>>({});
  const [roiResults, setRoiResultsState] = useState<Record<string, RoiResultSet>>({});
  const [paramSets, setParamSets] = useState<ParamSet[]>([]);
  const [activeParamSetId, setActiveParamSetIdState] = useState("");
  const [pipelineRuns, setPipelineRuns] = useState<Record<string, PipelineRun>>({});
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
        // projects saved before Step 5 have neither field: fall back to defaults
        setSegParamsState({ ...DEFAULT_SEG_PARAMS, ...(p.segParams ?? {}) });
        setSegSummaries(p.segSummaries ?? {});
        setNeuronRulesState({ ...DEFAULT_NEURON_RULES, ...(p.neuronRules ?? {}) });
        setNeuronMethodState(p.neuronMethod === "model" ? "model" : "rules");
        setClassifierReportState(p.classifierReport ?? null);
        setPyknosisRulesState({ ...DEFAULT_PYK_RULES, ...(p.pyknosisRules ?? {}) });
        setMorphParamsState({ ...DEFAULT_MORPH_PARAMS, ...(p.morphParams ?? {}) });
        setRois(p.rois ?? {});
        setRoiResultsState(p.roiResults ?? {});
        setParamSets(p.paramSets ?? []);
        setActiveParamSetIdState(p.activeParamSetId ?? "");
        setPipelineRuns(p.pipelineRuns ?? {});
      }
    } catch {}
    setReady(true);
  }, []);

  useEffect(() => {
    if (!ready) return;
    try {
      localStorage.setItem(KEY, JSON.stringify({
        groups, images, profiles, stainResults, segParams, segSummaries, neuronRules, neuronMethod, classifierReport,
        pyknosisRules, morphParams, rois, roiResults, paramSets, activeParamSetId, pipelineRuns,
      }));
    } catch {}
  }, [groups, images, profiles, stainResults, segParams, segSummaries, neuronRules, neuronMethod, classifierReport, pyknosisRules, morphParams, rois, roiResults, paramSets, activeParamSetId, pipelineRuns, ready]);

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
    setSegSummaries((r) => Object.fromEntries(Object.entries(r).filter(([k]) => !set.has(k))));
    setRois((r) => Object.fromEntries(Object.entries(r).filter(([k]) => !set.has(k))));
    setRoiResultsState((r) => Object.fromEntries(Object.entries(r).filter(([k]) => !set.has(k))));
    setPipelineRuns((r) => Object.fromEntries(Object.entries(r).filter(([k]) => !set.has(k))));
    ids.forEach((id) => {
      idbDelete("images", id).catch(() => {});
      idbDelete("thumbs", id).catch(() => {});
      idbDelete("segmentations", id).catch(() => {});
      idbDelete("thumbs", `qc:${id}`).catch(() => {});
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

  const setSegParams = useCallback((patch: Partial<SegParams>) => setSegParamsState((p) => ({ ...p, ...patch })), []);
  const setSegSummary = useCallback((imageId: string, s: SegSummary) => setSegSummaries((x) => ({ ...x, [imageId]: s })), []);
  const clearSegSummaries = useCallback(() => {
    setSegSummaries((cur) => {
      Object.keys(cur).forEach((id) => idbDelete("segmentations", id).catch(() => {}));
      return {};
    });
  }, []);

  const setNeuronRules = useCallback((patch: Partial<NeuronRules>) => setNeuronRulesState((r) => ({ ...r, ...patch })), []);
  const setNeuronMethod = useCallback((m: NeuronMethod) => setNeuronMethodState(m), []);
  const setClassifierReport = useCallback((r: ClassifierReport | null) => setClassifierReportState(r), []);
  const setPyknosisRules = useCallback((patch: Partial<PyknosisRules>) => setPyknosisRulesState((r) => ({ ...r, ...patch })), []);
  const setMorphParams = useCallback((patch: Partial<MorphParams>) => setMorphParamsState((r) => ({ ...r, ...patch })), []);
  const setImageRois = useCallback((imageId: string, list: Roi[]) => {
    setRois((r) => {
      const n = { ...r };
      if (list.length) n[imageId] = list; else delete n[imageId];
      return n;
    });
  }, []);
  const setRoiResults = useCallback((imageId: string, r: RoiResultSet) => setRoiResultsState((x) => ({ ...x, [imageId]: r })), []);
  const clearRoiResults = useCallback(() => setRoiResultsState({}), []);
  const addParamSet = useCallback((ps: ParamSet) => {
    setParamSets((x) => [...x.filter((y) => y.id !== ps.id), ps]);
    setActiveParamSetIdState(ps.id);
  }, []);
  const removeParamSet = useCallback((id: string) => {
    setParamSets((x) => x.filter((y) => y.id !== id));
    setActiveParamSetIdState((a) => (a === id ? "" : a));
  }, []);
  const setActiveParamSet = useCallback((id: string) => setActiveParamSetIdState(id), []);
  const setPipelineRun = useCallback((imageId: string, r: PipelineRun) => setPipelineRuns((x) => ({ ...x, [imageId]: r })), []);
  const clearPipelineRuns = useCallback(() => setPipelineRuns({}), []);

  return (
    <Ctx.Provider
      value={{
        ready, groups, images, profiles, stainResults, segParams, segSummaries,
        neuronRules, neuronMethod, classifierReport, pyknosisRules, morphParams, rois, roiResults,
        paramSets, activeParamSetId, pipelineRuns,
        addGroup, renameGroup, removeGroup,
        addImages, updateImages, removeImages,
        setProfile, removeProfile, setStainResult, clearStainResults,
        setSegParams, setSegSummary, clearSegSummaries,
        setNeuronRules, setNeuronMethod, setClassifierReport, setPyknosisRules, setMorphParams,
        setImageRois, setRoiResults, clearRoiResults,
        addParamSet, removeParamSet, setActiveParamSet, setPipelineRun, clearPipelineRuns,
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
