import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { FileText, ListChecks, BookOpen, Upload } from "lucide-react";
import { api, CaseRecord } from "../api";
import { useApp } from "../App";
import { groupFindings } from "../clinical";
import ImageStage from "../components/ImageStage";
import FindingsTab from "../components/FindingsTab";
import ReportTab from "../components/ReportTab";
import ReferencesTab from "../components/ReferencesTab";

type Tab = "findings" | "report" | "references";

export default function ReadingPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const { refresh } = useApp();
  const [c, setCase] = useState<CaseRecord | null>(null);
  const [tab, setTab] = useState<Tab>("findings");
  const [picked, setPicked] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setError(null);
    if (!id) { setCase(null); return; }
    if (c?.id === id) return;
    setPicked(null); setTab("findings");
    api.getCase(id).then(setCase).catch((e) => setError(e.message));
  }, [id]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!c || c.report_status !== "pending") return;
    const t = setInterval(() => api.getCase(c.id).then(setCase).catch(() => {}), 1500);
    return () => clearInterval(t);
  }, [c?.id, c?.report_status]); // eslint-disable-line react-hooks/exhaustive-deps

  const groups = useMemo(() => (c ? groupFindings(c) : []), [c]);
  const flagged = groups.filter((g) => g.status !== "negative");
  const selected = picked ?? flagged[0]?.id ?? null;
  const group = groups.find((g) => g.id === selected) ?? null;
  const update = (r: CaseRecord) => { setCase(r); refresh(); };

  if (!c) return <NewRead error={error} onDone={(r) => { setCase(r); setPicked(null); setTab("findings"); refresh(); navigate(`/cases/${r.id}`); }} />;

  const last = c.reviews[c.reviews.length - 1];
  const pill = last ? (last.decision === "rejected" ? ["rejected", "Draft discarded"] : ["signed", "Report signed"])
    : c.report_status === "pending" ? ["writing", "Preparing the draft"] : ["waiting", "Awaiting your read"];

  return (
    <div className="mv-read">
      <section className="mv-main">
        <header className="mv-head">
          <h1>Chest radiograph</h1>
          <span className="meta">{c.filename}</span>
          <span className="meta">Received {new Date(c.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}</span>
          <span className="meta">{c.mode === "fast" ? "Quick analysis" : "Thorough analysis"}</span>
          <span className="spacer" />
          <span className={`mv-pill ${pill[0]}`}><i />{pill[1]}</span>
        </header>
        <ImageStage c={c} group={group} firstShow={picked === null} />
      </section>

      <aside className="mv-side mv-glass" aria-label="Findings and report">
        <div className="mv-tabs" role="tablist">
          <button role="tab" aria-selected={tab === "findings"} onClick={() => setTab("findings")}>
            <ListChecks size={15} aria-hidden />Findings{flagged.length > 0 && <span className="badge">{flagged.length}</span>}
          </button>
          <button role="tab" aria-selected={tab === "report"} onClick={() => setTab("report")}><FileText size={15} aria-hidden />Report</button>
          <button role="tab" aria-selected={tab === "references"} onClick={() => setTab("references")}><BookOpen size={15} aria-hidden />References</button>
        </div>
        {tab === "findings" ? <FindingsTab c={c} groups={groups} selected={selected} onSelect={setPicked} onReport={() => setTab("report")} />
          : tab === "report" ? <ReportTab c={c} onChange={update} />
            : <ReferencesTab c={c} groups={groups} onAsked={() => api.getCase(c.id).then(setCase)} />}
      </aside>
    </div>
  );
}

function NewRead({ error: loadError, onDone }: { error: string | null; onDone: (c: CaseRecord) => void }) {
  const { info } = useApp();
  const modes = info ? Object.keys(info.modes) : [];
  const [mode, setMode] = useState("");
  const [busy, setBusy] = useState(false);
  const [over, setOver] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => { if (info && !mode && info.default_mode) setMode(info.default_mode); }, [info, mode]);

  async function upload(f: File) {
    setBusy(true); setError(null);
    try { onDone(await api.upload(f, mode)); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }

  return (
    <div className="mv-read">
      <section className="mv-main">
        <header className="mv-head"><h1>New read</h1><span className="meta">Open a frontal chest X-ray</span></header>
        <div className="mv-stage upload"><div className={`mv-drop${over ? " over" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
          onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f && !busy) upload(f); }}>
          <div className="box">
            <Upload className="icon" aria-hidden />
            <h2>{busy ? "Analysing the image" : "Drop a chest X-ray here"}</h2>
            <p>{busy ? "Findings and focus maps take a few seconds." : "Frontal view (PA or AP). DICOM, PNG or JPG, up to 25 MB."}</p>
            {busy ? <div className="mv-progress" role="progressbar" aria-label="Analysing"><i /></div> : (
              <>
                <input ref={input} type="file" accept=".png,.jpg,.jpeg,.dcm,.dicom" hidden onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
                <button className="mv-cta" style={{ width: "auto", display: "inline-block", padding: "12px 26px" }} disabled={!modes.length}
                  onClick={() => input.current?.click()}>Choose an image</button>
              </>
            )}
            {(error || loadError) && <p className="mv-err" style={{ marginTop: 16 }}>{error || loadError}</p>}
            {info && !modes.length && <p className="mv-err" style={{ marginTop: 16 }}>No analysis model is installed on this server.</p>}
          </div>
        </div></div>
      </section>
      <aside className="mv-side mv-glass" aria-label="Analysis options">
        <h2 style={{ margin: 0, fontSize: 16, fontWeight: 600 }}>Analysis</h2>
        <div className="mv-mode" role="group" aria-label="Analysis type">
          {modes.map((m) => (
            <button key={m} aria-pressed={mode === m} onClick={() => setMode(m)} disabled={busy}>
              <b>{m === "fast" ? "Quick" : "Thorough"}</b>
              <span>{m === "fast" ? "One network, results in about a second." : `${info?.modes[m].members.length ?? 3} networks combined, the most accurate. A few seconds.`}</span>
            </button>
          ))}
        </div>
        <h2 style={{ margin: "8px 0 0", fontSize: 16, fontWeight: 600 }}>How a read works</h2>
        <ol className="mv-steps">
          <li>The AI suggests findings, from likely to not suggested, with where it looked.</li>
          <li>You press each finding to check it on the image.</li>
          <li>You review the draft report, edit it if needed, and sign it.</li>
        </ol>
        <p className="mv-muted" style={{ marginTop: "auto" }}>
          The AI supports, never replaces, your reading. Every suggestion must be confirmed by a radiologist.
        </p>
      </aside>
    </div>
  );
}
