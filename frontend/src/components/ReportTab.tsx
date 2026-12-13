import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api, CaseRecord } from "../api";

const DONE: Record<string, string> = { approved: "Signed as drafted", edited: "Edited and signed", rejected: "Draft discarded" };

export default function ReportTab({ c, onChange }: { c: CaseRecord; onChange: (c: CaseRecord) => void }) {
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState("");
  const [comment, setComment] = useState("");
  const [reviewer, setReviewer] = useState(() => { try { return localStorage.getItem("reviewer") ?? ""; } catch { return ""; } });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const last = c.reviews[c.reviews.length - 1];

  async function decide(decision: "approved" | "edited" | "rejected") {
    setBusy(true); setError(null);
    try {
      try { localStorage.setItem("reviewer", reviewer); } catch { /* storage unavailable */ }
      onChange(await api.review(c.id, { decision, final_report: decision === "edited" ? text : undefined,
        comment: comment || undefined, reviewer: reviewer || undefined }));
      setEditing(false); setComment("");
    } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }
  async function redraft() { await api.regenerate(c.id); onChange({ ...c, report_status: "pending" }); }

  if (c.report_status === "pending")
    return (
      <div className="mv-scroll">
        <div className="mv-status"><span className="mv-pulse" />Writing the draft from the findings, then checking it.</div>
        <div className="mv-skel"><i style={{ width: "50%" }} /><i /><i /><i style={{ width: "80%" }} /><i style={{ width: "35%", marginTop: 10 }} /><i /><i style={{ width: "70%" }} /></div>
      </div>
    );
  if (c.report_status === "failed")
    return (
      <div className="mv-scroll">
        <p className="mv-err">The draft could not be written: {c.report?.error ?? "unknown error"}.</p>
        <button className="mv-btn" onClick={redraft}>Write the draft again</button>
      </div>
    );

  const md = last?.decision === "edited" && last.final_report_md ? last.final_report_md : c.report_md ?? "";
  return (
    <>
      <div className="mv-scroll">
        {last && (
          <div className={`mv-decision ${last.decision}`} role="status">
            <b>{DONE[last.decision]}</b>{last.reviewer && <> by {last.reviewer}</>},{" "}
            {new Date(last.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}
            {last.comment && <p>“{last.comment}”</p>}
          </div>
        )}
        {editing ? <textarea className="mv-editor" value={text} onChange={(e) => setText(e.target.value)} aria-label="Report text" />
          : <article className="mv-report"><ReactMarkdown remarkPlugins={[remarkGfm]}>{md}</ReactMarkdown></article>}
      </div>
      <div style={{ display: "grid", gap: 8 }}>
        <div className="mv-row">
          <label className="mv-field" style={{ flex: 1 }}>Radiologist
            <input className="mv-input" value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="Your name" />
          </label>
          <label className="mv-field" style={{ flex: 1.4 }}>Comment, optional
            <input className="mv-input" value={comment} onChange={(e) => setComment(e.target.value)} placeholder="What was wrong or missing?" />
          </label>
        </div>
        {editing ? (
          <div className="mv-row">
            <button className="mv-cta" style={{ flex: 2 }} disabled={busy || !text.trim()} onClick={() => decide("edited")}>Sign edited report</button>
            <button className="mv-btn" disabled={busy} onClick={() => setEditing(false)}>Cancel</button>
          </div>
        ) : (
          <>
            <button className="mv-cta" disabled={busy} onClick={() => decide("approved")}>Sign report</button>
            <div className="mv-row">
              <button className="mv-btn" disabled={busy} onClick={() => { setText(md); setEditing(true); }}>Edit</button>
              <button className="mv-btn danger" disabled={busy} onClick={() => decide("rejected")}>Discard</button>
              <button className="mv-btn" disabled={busy} onClick={redraft}>New draft</button>
            </div>
          </>
        )}
        {error && <p className="mv-err">{error}</p>}
      </div>
    </>
  );
}
