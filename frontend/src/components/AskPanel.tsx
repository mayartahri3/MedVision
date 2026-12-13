import { FormEvent, ReactNode, useState } from "react";
import { Answer, api, CaseRecord } from "../api";
import { useInfo } from "../App";

function withCitations(text: string): ReactNode[] {
  return text.split(/(\[\d+\])/g).map((part, i) => (/^\[\d+\]$/.test(part) ? <span key={i} className="cite">{part}</span> : part));
}

// Suggest only questions the reference library can answer (findings it covers).
function suggestions(c: CaseRecord, covered: string[]): string[] {
  const flagged = [...c.case.positive, ...c.case.uncertain].filter((f) => covered.includes(f.label)).slice(0, 2);
  const out = flagged.map((f) => `What are the radiographic signs of ${f.term}?`);
  if (flagged[0]) out.push(`What is the differential diagnosis of ${flagged[0].term}?`);
  return out.length ? out : ["How do you systematically read a chest X-ray?"];
}

function QA({ a }: { a: Answer }) {
  return (
    <div className="qa">
      <div className="q">{a.question}</div>
      <div className={`a${a.refused ? " refused" : ""}`}>{withCitations(a.answer)}</div>
      {a.citations.length > 0 && (
        <ol>
          {a.citations.map((s) => (
            <li key={s.n} value={s.n}><a href={s.url} target="_blank" rel="noreferrer">{s.title}</a>, {s.section}. {s.publisher}, {s.license}.</li>
          ))}
        </ol>
      )}
    </div>
  );
}

export default function AskPanel({ c, onAsked }: { c: CaseRecord; onAsked: () => void }) {
  const info = useInfo();
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function ask(question: string) {
    if (question.trim().length < 3) return;
    setBusy(true); setError(null);
    try { await api.ask(c.id, question.trim()); setQ(""); onAsked(); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }

  if (info && !info.knowledge_base.available)
    return <p className="empty">The reference library is not built yet. Run <code>python scripts/build_knowledge_base.py</code>, then restart the API.</p>;

  return (
    <>
      <p className="note" style={{ marginTop: 0 }}>
        Answers come only from {info?.knowledge_base.n_docs ?? "the"} reference documents (StatPearls, IDKD) and cite them.
        When the library does not cover a question, the assistant says so instead of guessing.
      </p>
      <form className="ask-form" onSubmit={(e: FormEvent) => { e.preventDefault(); ask(q); }}>
        <input className="input" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask about a finding, sign or differential"
          aria-label="Question" maxLength={500} />
        <button className="btn primary" disabled={busy || q.trim().length < 3}>{busy ? "Searching" : "Ask"}</button>
      </form>
      <div className="suggest">
        {suggestions(c, info?.knowledge_base.covered_labels ?? []).map((s) => <button key={s} onClick={() => ask(s)} disabled={busy}>{s}</button>)}
      </div>
      {busy && <div className="status-line"><span className="pulse" />Searching the references and checking citations.</div>}
      {error && <p className="error">{error}</p>}
      {[...c.questions].reverse().map((x) => <QA key={x.id} a={x.answer} />)}
    </>
  );
}
