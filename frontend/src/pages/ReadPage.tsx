import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { FileText, ListChecks, MessageSquareText, Plus } from "lucide-react";
import { api, CaseRecord, modeName } from "../api";
import { useInfo } from "../App";
import Viewer from "../components/Viewer";
import DropZone from "../components/DropZone";
import Findings from "../components/Findings";
import ReportPanel from "../components/ReportPanel";
import AskPanel from "../components/AskPanel";

type Tab = "findings" | "report" | "ask";
const REVIEW: Record<string, [string, string]> = {
  approved: ["Approved", "ok"], edited: ["Edited and signed off", "brand"], rejected: ["Draft rejected", "flag"],
};

export default function ReadPage() {
  const info = useInfo();
  const { id } = useParams();
  const navigate = useNavigate();
  const [c, setCase] = useState<CaseRecord | null>(null);
  const [mode, setMode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("findings");
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => { if (info && !mode && info.default_mode) setMode(info.default_mode); }, [info, mode]);

  useEffect(() => {
    if (!id) { setCase(null); return; }
    if (c?.id === id) return;
    setError(null);
    api.getCase(id).then((r) => { setCase(r); setSelected(r.heatmaps[0] ?? null); setTab("findings"); })
      .catch((e) => setError(e.message));
  }, [id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!c || c.report_status !== "pending") return;
    const t = setInterval(() => api.getCase(c.id).then(setCase).catch(() => {}), 1500);
    return () => clearInterval(t);
  }, [c?.id, c?.report_status]); // eslint-disable-line react-hooks/exhaustive-deps

  async function upload(file: File) {
    setBusy(true); setError(null);
    try {
      const r = await api.upload(file, mode);
      setCase(r); setSelected(r.heatmaps[0] ?? null); setTab("findings");
      navigate(`/cases/${r.id}`);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const flagged = c ? c.case.positive.length : 0;
  const uncertain = c ? c.case.uncertain.length : 0;
  const last = c?.reviews[c.reviews.length - 1];
  const reg = c ? info?.modes[c.mode]?.registry : null;

  return (
    <>
      <header className="casebar">
        {c ? (
          <>
            <h1>{c.filename}</h1>
            <span className="meta">
              <span>{new Date(c.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}</span>
              <span className="chip">{modeName(c.mode)}{reg ? `, ${reg.name} v${reg.version}` : ""}</span>
              {flagged > 0 && <span className="chip flag">{flagged} flagged</span>}
              {uncertain > 0 && <span className="chip unsure">{uncertain} uncertain</span>}
              {!flagged && !uncertain && <span className="chip ok">nothing flagged</span>}
              {last ? <span className={`chip ${REVIEW[last.decision][1]}`}>{REVIEW[last.decision][0]}</span>
                : c.report_status === "ready" ? <span className="chip">Awaiting review</span> : null}
            </span>
            <span className="spacer" />
            <button className="btn" onClick={() => navigate("/read")}><Plus aria-hidden />New read</button>
          </>
        ) : (
          <>
            <h1>New read</h1>
            <span className="meta">Open a frontal chest X-ray to get findings, attention maps and a draft report.</span>
          </>
        )}
      </header>
      <div className="workspace-body">
        <section className="viewer" aria-label="Image viewer">
          {c ? <Viewer c={c} selected={selected} onSelect={setSelected} />
            : <DropZone busy={busy} error={error} mode={mode} setMode={setMode} onFile={upload} />}
        </section>
        <aside className="side" aria-label="Case details">
          <div className="tabs" role="tablist">
            <button role="tab" aria-selected={tab === "findings"} onClick={() => setTab("findings")}>
              <ListChecks size={16} aria-hidden />Findings{c && <span className="count">{flagged + uncertain}</span>}
            </button>
            <button role="tab" aria-selected={tab === "report"} onClick={() => setTab("report")}>
              <FileText size={16} aria-hidden />Draft report{c?.report_status === "pending" && <span className="count">writing</span>}
            </button>
            <button role="tab" aria-selected={tab === "ask"} onClick={() => setTab("ask")}>
              <MessageSquareText size={16} aria-hidden />References
            </button>
          </div>
          <div className="side-body" role="tabpanel">
            {error && c === null && id && <p className="error">{error}</p>}
            {!c ? <Intro /> : tab === "findings" ? <Findings c={c} selected={selected} onSelect={setSelected} />
              : tab === "report" ? <ReportPanel c={c} onChange={setCase} />
                : <AskPanel c={c} onAsked={() => api.getCase(c.id).then(setCase)} />}
          </div>
        </aside>
      </div>
    </>
  );
}

function Intro() {
  const info = useInfo();
  return (
    <div className="note" style={{ fontSize: "var(--t0)", lineHeight: 1.6 }}>
      <p style={{ marginTop: 0 }}>For each image you get:</p>
      <ul style={{ paddingLeft: "1.1rem" }}>
        <li>calibrated probabilities for 15 findings, each placed on its own decision band;</li>
        <li>Grad-CAM attention maps for every flagged or uncertain finding;</li>
        <li>a draft report written by {info?.llm.available ? info.llm.model : "the template"}, checked by guardrails;</li>
        <li>cited answers from {info?.knowledge_base.n_docs ?? "the"} reference documents.</li>
      </ul>
      <p>You approve, edit or reject each draft. Decisions feed the monitoring page and MLflow.</p>
    </div>
  );
}
