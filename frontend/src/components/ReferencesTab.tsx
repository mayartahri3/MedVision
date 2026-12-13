import { FormEvent, ReactNode, useState } from "react";
import { api, CaseRecord } from "../api";
import { useApp } from "../App";
import { Group } from "../clinical";

const cite = (t: string): ReactNode[] =>
  t.split(/(\[\d+\])/g).map((p, i) => (/^\[\d+\]$/.test(p) ? <span key={i} className="mv-cite">{p}</span> : p));

export default function ReferencesTab({ c, groups, onAsked }: { c: CaseRecord; groups: Group[]; onAsked: () => void }) {
  const { info } = useApp();
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const covered = info?.knowledge_base.covered_labels ?? [];
  const flagged = groups.filter((g) => g.status !== "negative" && g.members.some((m) => covered.includes(m.label))).slice(0, 2);
  const suggestions = flagged.length
    ? [...flagged.map((g) => `What are the radiographic signs of ${g.name.toLowerCase()}?`), `What is the differential diagnosis of ${flagged[0].name.toLowerCase()}?`]
    : ["How do you read a chest X-ray systematically?"];

  async function ask(question: string) {
    if (question.trim().length < 3) return;
    setBusy(true); setError(null);
    try { await api.ask(c.id, question.trim()); setQ(""); onAsked(); }
    catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }

  if (info && !info.knowledge_base.available)
    return <div className="mv-scroll"><p className="mv-muted">The reference library is not installed on this server.</p></div>;

  return (
    <div className="mv-scroll">
      <p className="mv-muted" style={{ margin: 0 }}>
        Answers come only from {info?.knowledge_base.n_docs ?? "the"} medical references (StatPearls, IDKD) and cite them.
        If they do not cover a question, the assistant says so.
      </p>
      <form className="mv-row" onSubmit={(e: FormEvent) => { e.preventDefault(); ask(q); }}>
        <input className="mv-input" style={{ flex: 1 }} value={q} onChange={(e) => setQ(e.target.value)} maxLength={500}
          placeholder="Ask about a sign or a differential" aria-label="Question" />
        <button className="mv-btn" style={{ flex: "none" }} disabled={busy || q.trim().length < 3}>{busy ? "Searching" : "Ask"}</button>
      </form>
      <div className="mv-suggest">{suggestions.map((s) => <button key={s} onClick={() => ask(s)} disabled={busy}>{s}</button>)}</div>
      {busy && <div className="mv-status"><span className="mv-pulse" />Searching the references…</div>}
      {error && <p className="mv-err">{error}</p>}
      {[...c.questions].reverse().map((x) => (
        <div className="mv-qa" key={x.id}>
          <div className="q">{x.answer.question}</div>
          <div className={`a${x.answer.refused ? " refused" : ""}`}>{cite(x.answer.answer)}</div>
          {x.answer.citations.length > 0 && (
            <ol>{x.answer.citations.map((s) => (
              <li key={s.n} value={s.n}><a href={s.url} target="_blank" rel="noreferrer">{s.title}</a>, {s.section}. {s.license}.</li>
            ))}</ol>
          )}
        </div>
      ))}
    </div>
  );
}
