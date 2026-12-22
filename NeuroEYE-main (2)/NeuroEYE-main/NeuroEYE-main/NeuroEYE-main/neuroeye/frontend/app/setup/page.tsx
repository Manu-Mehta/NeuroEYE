"use client";
import { useProject } from "@/lib/store";

export default function SetupPage() {
  const { groups, addGroup, renameGroup, removeGroup, ready } = useProject();
  if (!ready) return null;

  return (
    <>
      <h1>Project Setup</h1>
      <p className="sub">Define experimental groups. Rename them any time; all later data follows the new names.</p>
      <div className="card">
        {groups.map((g) => (
          <div className="row" key={g.id}>
            <input type="text" value={g.name} onChange={(e) => renameGroup(g.id, e.target.value)} aria-label={`Name of ${g.id}`} />
            <button className="ghost" disabled={g.id === "control"} onClick={() => removeGroup(g.id)}>Remove</button>
          </div>
        ))}
        <button onClick={addGroup}>+ Add test group</button>
      </div>
    </>
  );
}
