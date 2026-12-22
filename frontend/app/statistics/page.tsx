"use client";
import { Fragment, useMemo, useRef, useState } from "react";
import { downloadCsv } from "@/lib/csv";
import { roiTidyRecords } from "@/lib/regions";
import {
  Correction, RegionLevel, StatDetail, StatsResponse, TEST_LABELS, buildStatsRows, fingerprint, fmtN, fmtP, runStats,
} from "@/lib/stats";
import { useProject } from "@/lib/store";

const starColor = (s?: string) => (!s || s === "ns" ? "var(--muted)" : "#3fb950");
const detailKey = (d: { region: string; parameter: string }) => `${d.region}||${d.parameter}`;

export default function StatisticsPage() {
  const { ready, groups, images, roiResults } = useProject();
  const [level, setLevel] = useState<RegionLevel>("region");
  const [correction, setCorrection] = useState<Correction>("holm");
  const [excludedGroups, setExcludedGroups] = useState<Set<string>>(new Set());
  const [excludedParams, setExcludedParams] = useState<Set<string>>(new Set());
  const [filter, setFilter] = useState("");
  const [overrides, setOverrides] = useState<Record<string, string>>({});
  const [resp, setResp] = useState<{ data: StatsResponse; key: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [open, setOpen] = useState<Set<string>>(new Set());
  const [regionView, setRegionView] = useState("all");
  const [onlySig, setOnlySig] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const groupName = (id: string) => groups.find((g) => g.id === id)?.name ?? "Unassigned";
  const tidy = useMemo(() => roiTidyRecords(images, roiResults, groupName), [images, roiResults, groups]); // eslint-disable-line react-hooks/exhaustive-deps
  const { rows, parameters } = useMemo(() => buildStatsRows(tidy, level), [tidy, level]);

  const groupNames = useMemo(() => groups.map((g) => g.name).filter((n) => rows.some((r) => r.group === n)), [groups, rows]);
  const activeGroups = groupNames.filter((n) => !excludedGroups.has(n));
  const activeParams = parameters.filter((p) => !excludedParams.has(p));
  const shownParams = parameters.filter((p) => p.toLowerCase().includes(filter.toLowerCase()));
  const regionsInData = useMemo(() => [...new Set(rows.map((r) => String(r.region)))].sort(), [rows]);

  // How many animals each group has, per region (the n of the tests).
  const animalCounts = useMemo(() => {
    const m: Record<string, Record<string, Set<string>>> = {};
    for (const r of rows) {
      if (!r.animal) continue;
      ((m[String(r.region)] ??= {})[String(r.group)] ??= new Set()).add(String(r.animal));
    }
    return m;
  }, [rows]);
  const noAnimal = rows.filter((r) => !r.animal).length;
  const lowN = regionsInData.some((rg) => activeGroups.some((g) => (animalCounts[rg]?.[g]?.size ?? 0) < 3));

  const inputKey = fingerprint({ rows, activeGroups, activeParams, correction });
  const stale = !!resp && resp.key !== inputKey;

  async function run(nextOverrides: Record<string, string> = overrides) {
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;
    setBusy(true); setError("");
    try {
      const body = {
        rows, parameters: activeParams, groups: activeGroups, correction,
        overrides: Object.entries(nextOverrides).map(([k, test]) => { const [region, parameter] = k.split("||"); return { region, parameter, test }; }),
      };
      const data = await runStats(body, ac.signal);
      setResp({ data, key: inputKey });
    } catch (e) {
      if ((e as Error).name !== "AbortError") setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  function setOverride(d: StatDetail, test: string) {
    const k = detailKey(d);
    const next = { ...overrides };
    if (test === "") delete next[k]; else next[k] = test;
    setOverrides(next);
    run(next);
  }
  const toggle = <T,>(set: Set<T>, v: T, on: (s: Set<T>) => void) => { const n = new Set(set); n.has(v) ? n.delete(v) : n.add(v); on(n); };

  const details = (resp?.data.details ?? []).filter((d) => (regionView === "all" || d.region === regionView) && (!onlySig || (d.p ?? 1) < 0.05));
  const canRun = rows.length > 0 && activeGroups.length >= 2 && activeParams.length > 0 && !busy;

  if (!ready) return <p className="sub">Loading project…</p>;

  return (
    <>
      <h1>Statistics</h1>
      <p className="sub">
        Group comparison with <b>the animal as the unit of replication</b>: all ROIs of an animal (per region) are averaged first, then groups are compared,
        separately for every parameter and every region. The test is chosen from the data (Shapiro-Wilk, Levene) and you can override it.
      </p>

      {rows.length === 0 && (
        <div className="card pending">No ROI results yet. Run the batch pipeline (Step 10) or the ROI analysis (Step 4 · Regions) first; this page uses that table.</div>
      )}

      {rows.length > 0 && (
        <>
          <div className="card">
            <div className="row" style={{ flexWrap: "wrap", gap: 16 }}>
              <label className="chk">Regions:&nbsp;
                <select value={level} onChange={(e) => setLevel(e.target.value as RegionLevel)}>
                  <option value="region">each ROI label (CA1, CA3, DG …)</option>
                  <option value="region_group">pooled (Hippocampus = CA1+CA2+CA3+DG)</option>
                </select>
              </label>
              <label className="chk">Post-hoc correction:&nbsp;
                <select value={correction} onChange={(e) => setCorrection(e.target.value as Correction)}>
                  <option value="holm">Holm</option>
                  <option value="bonferroni">Bonferroni</option>
                </select>
              </label>
              <span className="badge">{rows.length} ROI rows · {regionsInData.length} region(s)</span>
            </div>

            <div style={{ marginTop: 8 }}>
              <b style={{ fontSize: 13 }}>Groups to compare</b>
              <div className="row" style={{ flexWrap: "wrap", margin: "6px 0 0" }}>
                {groupNames.map((n) => (
                  <label key={n} className="chk"><input type="checkbox" checked={!excludedGroups.has(n)} onChange={() => toggle(excludedGroups, n, setExcludedGroups)} /> {n}</label>
                ))}
              </div>
            </div>

            <table className="tbl small" style={{ marginTop: 12 }}>
              <thead><tr><th>Animals per group</th>{activeGroups.map((g) => <th key={g}>{g}</th>)}</tr></thead>
              <tbody>
                {regionsInData.map((rg) => (
                  <tr key={rg}><td>{rg}</td>{activeGroups.map((g) => {
                    const n = animalCounts[rg]?.[g]?.size ?? 0;
                    return <td key={g} style={n < 3 ? { color: "#e3c565" } : undefined}>{n}</td>;
                  })}</tr>
                ))}
              </tbody>
            </table>
            {lowN && <div className="card warn" style={{ marginTop: 10 }}>Some group has fewer than 3 animals in a region: normality cannot be checked there and the tests have little power. Treat those results with caution.</div>}
            {noAnimal > 0 && <div className="card warn" style={{ marginTop: 10 }}>{noAnimal} ROI row(s) have no animal ID and are left out. Set the animal ID on the Image Upload page.</div>}

            <details style={{ marginTop: 12 }}>
              <summary style={{ cursor: "pointer", fontSize: 13 }}>Parameters ({activeParams.length} of {parameters.length} selected)</summary>
              <div className="row" style={{ marginTop: 8, flexWrap: "wrap" }}>
                <input type="text" placeholder="filter parameters…" value={filter} onChange={(e) => setFilter(e.target.value)} style={{ maxWidth: 240 }} />
                <button className="ghost" style={{ color: "var(--text)" }} onClick={() => setExcludedParams(new Set())}>Select all</button>
                <button className="ghost" style={{ color: "var(--text)" }} onClick={() => setExcludedParams(new Set(parameters))}>Select none</button>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(230px, 1fr))", gap: 4, maxHeight: 260, overflow: "auto" }}>
                {shownParams.map((p) => (
                  <label key={p} className="chk"><input type="checkbox" checked={!excludedParams.has(p)} onChange={() => toggle(excludedParams, p, setExcludedParams)} /> {p}</label>
                ))}
              </div>
            </details>

            <div className="row" style={{ marginTop: 14, flexWrap: "wrap" }}>
              <button disabled={!canRun} onClick={() => run()}>{busy ? "Calculating…" : resp ? "Re-run analysis" : "Run statistics"}</button>
              {activeGroups.length < 2 && <span className="badge bad">select at least two groups</span>}
              {stale && <span className="badge bad">data or settings changed: re-run</span>}
            </div>
            {error && <div className="card warn" style={{ marginTop: 8 }}>{error}</div>}
          </div>

          {resp && (
            <div className="card" style={{ marginTop: 16 }}>
              <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
                <b>Results</b>
                <span className="badge">{resp.data.n_animals} animals · {resp.data.details.length} comparisons · {resp.data.correction} correction</span>
              </div>
              <div className="row" style={{ flexWrap: "wrap" }}>
                <label className="chk">Region:&nbsp;
                  <select value={regionView} onChange={(e) => setRegionView(e.target.value)}>
                    <option value="all">all</option>
                    {regionsInData.map((r) => <option key={r} value={r}>{r}</option>)}
                  </select>
                </label>
                <label className="chk"><input type="checkbox" checked={onlySig} onChange={(e) => setOnlySig(e.target.checked)} /> significant only (p &lt; 0.05)</label>
                <button className="ghost" style={{ color: "var(--text)" }} onClick={() => downloadCsv("stats_results.csv", resp.data.results)}>Download stats_results.csv</button>
                <button className="ghost" style={{ color: "var(--text)" }} onClick={() => downloadCsv("animal_level.csv", resp.data.animal_level)}>Download animal_level.csv</button>
              </div>
              <p className="sub" style={{ fontSize: 12, margin: "0 0 8px" }}>
                ns p&gt;0.05 · * p&lt;0.05 · ** p&lt;0.01 · *** p&lt;0.001 · **** p&lt;0.0001. p values are not adjusted across the many parameters and regions listed here; treat them as exploratory unless you pre-specified the comparisons.
              </p>
              <div style={{ overflowX: "auto" }}>
                <table className="tbl">
                  <thead><tr><th>Region</th><th>Parameter</th><th>Test (override)</th><th>p</th><th></th><th>Effect size</th><th>n animals</th><th></th></tr></thead>
                  <tbody>
                    {details.map((d) => {
                      const k = detailKey(d);
                      const isOpen = open.has(k);
                      return (
                        <Fragment key={k}>
                          <tr>
                            <td>{d.region}</td><td>{d.parameter}</td>
                            <td>
                              {d.error ? <span className="badge bad" title={d.error}>{d.error}</span> : (
                                <select value={overrides[k] ?? ""} onChange={(e) => setOverride(d, e.target.value)} disabled={busy} title={d.reason}>
                                  <option value="">auto: {d.test_label}</option>
                                  {d.allowed_tests.filter((t) => t !== d.test || overrides[k]).map((t) => <option key={t} value={t}>{TEST_LABELS[t]}</option>)}
                                </select>
                              )}
                              {d.overridden && <span className="badge bad" style={{ marginLeft: 6 }}>overridden</span>}
                            </td>
                            <td>{fmtP(d.p)}</td>
                            <td style={{ color: starColor(d.stars), fontWeight: 700 }}>{d.stars ?? ""}</td>
                            <td>{d.effect_size_name ? `${fmtN(d.effect_size, 2)} (${d.effect_size_name})` : "–"}</td>
                            <td>{d.n_per_group ? Object.values(d.n_per_group).join(" / ") : "–"}</td>
                            <td>{!d.error && <button className="ghost" style={{ color: "var(--text)" }} onClick={() => toggle(open, k, setOpen)}>{isOpen ? "Hide" : "Details"}</button>}</td>
                          </tr>
                          {isOpen && <tr><td colSpan={8}><Detail d={d} /></td></tr>}
                        </Fragment>
                      );
                    })}
                  </tbody>
                </table>
                {details.length === 0 && <p className="sub" style={{ marginTop: 10 }}>Nothing to show with these filters.</p>}
              </div>
            </div>
          )}
        </>
      )}
    </>
  );
}

function Detail({ d }: { d: StatDetail }) {
  const a = d.assumptions;
  return (
    <div style={{ padding: "6px 4px 10px", fontSize: 13 }}>
      <p style={{ margin: "0 0 6px" }}><b>{d.test_label}</b>: {d.reason}</p>
      {d.warning && <div className="card warn" style={{ margin: "6px 0" }}>{d.warning}</div>}
      <p className="sub" style={{ fontSize: 12, margin: "0 0 8px" }}>
        statistic = {fmtN(d.statistic)}{d.df ? ` · df = ${d.df.map((x) => fmtN(x, 1)).join(", ")}` : ""} · p = {fmtP(d.p)}
        {d.effect_size_name ? ` · ${d.effect_size_name} = ${fmtN(d.effect_size, 3)}` : ""}
        {d.ci_low !== null && d.ci_low !== undefined ? ` · 95% CI [${fmtN(d.ci_low)}, ${fmtN(d.ci_high)}] (${d.ci_note})` : d.ci_note ? ` · ${d.ci_note}` : ""}
      </p>
      <table className="tbl small">
        <thead><tr><th>Group</th><th>n</th><th>mean</th><th>SD</th><th>SEM</th><th>median</th><th>IQR</th><th>Shapiro p</th></tr></thead>
        <tbody>
          {d.descriptives?.map((s) => (
            <tr key={s.group}><td>{s.group}</td><td>{s.n}</td><td>{fmtN(s.mean)}</td><td>{fmtN(s.sd)}</td><td>{fmtN(s.sem)}</td><td>{fmtN(s.median)}</td><td>{fmtN(s.iqr)}</td>
              <td>{a?.shapiro[s.group]?.p == null ? "–" : fmtP(a.shapiro[s.group].p)}</td></tr>
          ))}
        </tbody>
      </table>
      {a && <p className="sub" style={{ fontSize: 12, margin: "6px 0" }}>Levene (Brown-Forsythe) p = {fmtP(a.levene.p)} · normality {a.normal ? "not rejected" : "rejected"} · variances {a.equal_var ? "equal" : "unequal"}</p>}
      {!!d.pairwise?.length && (
        <table className="tbl small">
          <thead><tr><th>Comparison</th><th>mean diff</th><th>p</th><th>adjusted p</th><th></th><th>95% CI</th><th>method</th></tr></thead>
          <tbody>
            {d.pairwise.map((p) => (
              <tr key={p.group1 + p.group2}>
                <td>{p.group1} vs {p.group2}</td><td>{fmtN(p.mean_diff)}</td><td>{fmtP(p.p)}</td><td>{fmtP(p.p_adj)}</td>
                <td style={{ color: starColor(p.stars), fontWeight: 700 }}>{p.stars}</td>
                <td>{p.ci_low == null ? "–" : `[${fmtN(p.ci_low)}, ${fmtN(p.ci_high)}]`}</td><td>{p.method}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
