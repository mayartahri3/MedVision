import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, CaseSummary, when } from "../api";

const DECISION: Record<string, [string, string]> = {
  approved: ["Approved", "ok"],
  edited: ["Edited", "unsure"],
  rejected: ["Rejected", "flag"],
};

export default function HistoryPage() {
  const [rows, setRows] = useState<CaseSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.cases().then(setRows).catch((e) => setError(e.message)); }, []);

  return (
    <div className="page">
      <h1>Worklist</h1>
      <p className="lead">Every image read on this server, newest first. Open one to review its draft report.</p>
      {error && <p className="error">{error}</p>}
      {rows && !rows.length && <p className="empty">No images read yet. <Link to="/">Read the first one.</Link></p>}
      {rows && rows.length > 0 && (
        <div className="scroll-x"><table className="list">
          <thead>
            <tr><th>Read</th><th>Image</th><th>Flagged</th><th>Uncertain</th><th>Model</th><th>Review</th></tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.id}>
                <td>{when(r.created_at)}</td>
                <td><Link to={`/cases/${r.id}`}>{r.filename}</Link></td>
                <td>{r.positive.length ? r.positive.map((l) => <span key={l} className="pill flag">{l.replace(/_/g, " ")}</span>).reduce((a, b) => <>{a} {b}</>) : "none"}</td>
                <td>{r.uncertain.length ? r.uncertain.map((l) => <span key={l} className="pill unsure">{l.replace(/_/g, " ")}</span>).reduce((a, b) => <>{a} {b}</>) : "none"}</td>
                <td>{r.mode}</td>
                <td>
                  {r.decision ? <span className={`pill ${DECISION[r.decision][1]}`}>{DECISION[r.decision][0]}</span>
                    : r.report_status === "ready" ? "waiting for review" : r.report_status}
                </td>
              </tr>
            ))}
          </tbody>
        </table></div>
      )}
    </div>
  );
}
