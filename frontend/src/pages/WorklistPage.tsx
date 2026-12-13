import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, CaseSummary } from "../api";
import { useApp } from "../App";
import { GROUPS } from "../clinical";

type Filter = "all" | "toread" | "signed" | "discarded";
const groupOf = (label: string) => GROUPS.find((g) => g.members.includes(label))?.name ?? label.replace(/_/g, " ");
const uniq = (xs: string[]) => [...new Set(xs)];

export default function WorklistPage() {
  const { cases } = useApp();
  const navigate = useNavigate();
  const [filter, setFilter] = useState<Filter>("all");
  const [q, setQ] = useState("");
  const match = (c: CaseSummary, f: Filter) => f === "all" || (f === "toread" && !c.decision) ||
    (f === "signed" && (c.decision === "approved" || c.decision === "edited")) || (f === "discarded" && c.decision === "rejected");
  const rows = useMemo(() => (cases ?? []).filter((c) => match(c, filter) && c.filename.toLowerCase().includes(q.toLowerCase())), [cases, filter, q]);

  return (
    <div className="mv-page">
      <h1>Worklist</h1>
      <p className="lead">Every study read on this workstation, newest first.</p>
      <div className="mv-filters">
        <div className="mv-seg" role="group" aria-label="Status">
          {([["all", "All"], ["toread", "To read"], ["signed", "Signed"], ["discarded", "Discarded"]] as [Filter, string][]).map(([f, t]) => (
            <button key={f} aria-pressed={filter === f} onClick={() => setFilter(f)}>{t} {(cases ?? []).filter((c) => match(c, f)).length}</button>
          ))}
        </div>
        <input className="mv-input" style={{ width: 240 }} placeholder="Search by file name" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search by file name" />
      </div>
      <div className="mv-tablewrap mv-glass">
        <table className="mv-table">
          <thead><tr><th aria-label="Image" /><th>Study</th><th>Received</th><th>Likely</th><th>Possible</th><th>Status</th></tr></thead>
          <tbody>
            {rows.map((c) => (
              <tr key={c.id} tabIndex={0} onClick={() => navigate(`/cases/${c.id}`)} onKeyDown={(e) => e.key === "Enter" && navigate(`/cases/${c.id}`)}>
                <td style={{ width: 60 }}><img src={api.imageUrl(c.id)} alt="" loading="lazy" /></td>
                <td><b>Chest radiograph</b><div className="mv-muted">{c.filename}</div></td>
                <td>{new Date(c.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}</td>
                <td>{c.positive.length ? uniq(c.positive.map(groupOf)).map((g) => <span key={g} className="mv-chip likely">{g}</span>) : <span className="mv-muted">none</span>}</td>
                <td>{c.uncertain.length ? uniq(c.uncertain.map(groupOf)).map((g) => <span key={g} className="mv-chip possible">{g}</span>) : <span className="mv-muted">none</span>}</td>
                <td>{c.decision === "rejected" ? <span className="mv-chip likely">Discarded</span>
                  : c.decision ? <span className="mv-chip clear">Signed</span>
                    : <span className="mv-chip possible">To read</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {cases && !rows.length && <p className="mv-muted" style={{ padding: 16 }}>No study matches. Use New read to open one.</p>}
      </div>
    </div>
  );
}
