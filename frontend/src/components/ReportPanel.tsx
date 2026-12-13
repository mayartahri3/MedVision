import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { CircleCheck, CircleX, PencilLine, RefreshCw } from "lucide-react";
import { api, CaseRecord } from "../api";

const SOURCE: Record<string, [string, string]> = {
  llm: ["Passed all guardrail checks", "ok"],
  llm_after_retry: ["Corrected after a guardrail check", "unsure"],
  template_fallback: ["Template fallback", "flag"],
};
const DECIDED: Record<string, string> = { approved: "Approved as drafted", edited: "Edited and signed off", rejected: "Draft rejected" };

export default function ReportPanel({ c, onChange }: { c: CaseRecord; onChange: (c: CaseRecord) => void }) {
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
      const r = await api.review(c.id, { decision, final_report: decision === "edited" ? text : undefined,
        comment: comment || undefined, reviewer: reviewer || undefined });
      onChange(r); setEditing(false); setComment("");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function regenerate() {
    await api.regenerate(c.id);
    onChange({ ...c, report_status: "pending" });
  }

  if (c.report_status === "pending")
    return (
      <div role="status">
        <div className="status-line"><span className="pulse" />Writing the draft from the model findings, then checking it.</div>
        <div className="skeleton"><i style={{ width: "40%" }} /><i /><i /><i style={{ width: "85%" }} /><i style={{ width: "30%", marginTop: 12 }} /><i /><i style={{ width: "70%" }} /></div>
      </div>
    );

  if (c.report_status === "failed")
    return (
      <>
        <p className="error">The draft could not be written: {c.report?.error ?? "unknown error"}.</p>
        <button className="btn" onClick={regenerate}><RefreshCw aria-hidden />Write the draft again</button>
      </>
    );

  const md = last?.decision === "edited" && last.final_report_md ? last.final_report_md : c.report_md ?? "";
  const src = c.report ? SOURCE[c.report.source] : null;

  return (
    <>
      {c.report && (
        <div className="provenance">
          {src && <span className={`chip ${src[1]}`}>{src[0]}</span>}
          <span>{c.report.llm_model}, {c.report.latency_s?.toFixed(1)} s</span>
        </div>
      )}

      {last && (
        <div className={`decision ${last.decision}`} role="status">
          {last.decision === "rejected" ? <CircleX aria-hidden /> : last.decision === "edited" ? <PencilLine aria-hidden /> : <CircleCheck aria-hidden />}
          <div>
            <b>{DECIDED[last.decision]}</b>{last.reviewer && <> by {last.reviewer}</>},{" "}
            {new Date(last.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}
            {last.decision === "edited" && last.edit_ratio != null && <>, {Math.round(last.edit_ratio * 100)}% of the text changed</>}
            {last.comment && <p>“{last.comment}”</p>}
          </div>
        </div>
      )}

      {editing ? <textarea className="editor" value={text} onChange={(e) => setText(e.target.value)} aria-label="Report text (Markdown)" />
        : <article className="report-paper"><ReactMarkdown remarkPlugins={[remarkGfm]}>{md}</ReactMarkdown></article>}

      <div className="signoff">
        <div className="row">
          <label className="field">Reviewer
            <input className="input" value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="Your name" />
          </label>
          <label className="field">Comment, optional
            <input className="input" value={comment} onChange={(e) => setComment(e.target.value)} placeholder="What was wrong or missing?" />
          </label>
        </div>
        <div className="actions">
          {editing ? (
            <>
              <button className="btn primary" disabled={busy || !text.trim()} onClick={() => decide("edited")}><PencilLine aria-hidden />Sign off edited report</button>
              <button className="btn ghost" disabled={busy} onClick={() => setEditing(false)}>Cancel editing</button>
            </>
          ) : (
            <>
              <button className="btn approve" disabled={busy} onClick={() => decide("approved")}><CircleCheck aria-hidden />Approve draft</button>
              <button className="btn" disabled={busy} onClick={() => { setText(md); setEditing(true); }}><PencilLine aria-hidden />Edit draft</button>
              <button className="btn reject" disabled={busy} onClick={() => decide("rejected")}><CircleX aria-hidden />Reject draft</button>
              <button className="btn ghost" disabled={busy} onClick={regenerate}><RefreshCw aria-hidden />Write a new draft</button>
            </>
          )}
        </div>
        {error && <p className="error">{error}</p>}
      </div>

      {c.report && (
        <details className="trace">
          <summary>How this draft was made</summary>
          <p>
            The language model wrote the findings and impression from the structured model output only. Guardrails then checked
            it for unsupported or omitted findings, missing hedges, wrong numbers and unsafe content. {c.report.attempts} attempt(s).
            Uncertainty warnings, limitations and the disclaimer are never written by the language model.
          </p>
          {c.report.violations_first?.length > 0 && (
            <>
              <p>Caught in the first draft and corrected:</p>
              <ul>{c.report.violations_first.map((v, i) => <li key={i}><b>{v.type.replace(/_/g, " ")}</b>: {v.detail}</li>)}</ul>
            </>
          )}
        </details>
      )}
    </>
  );
}
