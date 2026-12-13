import { useEffect, useState } from "react";
import { api, label, Monitoring, share } from "../api";
import { Columns, DecisionBar, HBars, RateDots } from "../components/charts";

const SOURCE: Record<string, string> = {
  llm: "Language model, passed first time", llm_after_retry: "Language model, after one retry",
  template_fallback: "Template fallback",
};
const sec = (v: number | null | undefined) => (v == null ? "n/a" : v < 1 ? `${Math.round(v * 1000)} ms` : `${v.toFixed(1)} s`);

export default function MonitoringPage() {
  const [m, setM] = useState<Monitoring | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [kind, setKind] = useState<"positive" | "uncertain">("positive");
  useEffect(() => { api.monitoring().then(setM).catch((e) => setError(e.message)); }, []);

  if (error) return <div className="page"><p className="error">{error}</p></div>;
  if (!m) return <div className="page"><div className="skeleton"><i /><i /><i /></div></div>;

  const rates = [...m.flag_rates]
    .map((f) => ({ label: label(f.label),
      observed: kind === "positive" ? f.observed_positive : f.observed_uncertain,
      expected: kind === "positive" ? f.expected_positive : f.expected_uncertain }))
    .sort((a, b) => b.observed - a.observed);
  const hist = m.findings_per_image.histogram;
  const bins = [0, 0.1, 0.2, 0.3, 0.5, 1.01];
  const edits = bins.slice(0, -1).map((b, i) => ({
    key: String(b), label: `${Math.round(b * 100)}–${Math.min(100, Math.round(bins[i + 1] * 100))}%`,
    value: m.reviews.edit_ratios.filter((e) => e >= b && e < bins[i + 1]).length,
  }));

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Monitoring</h1>
          <p>How the deployed system behaves on the images it actually receives, compared with the test set. Every event is also streamed to MLflow.</p>
        </div>
      </header>

      <p className="note" style={{ marginTop: 0 }}>
        {m.mlflow.run_id
          ? <>MLflow: run <code>{m.mlflow.run_id.slice(0, 12)}</code> in experiment <code>{m.mlflow.experiment}</code> ({m.mlflow.tracking}), {m.mlflow.events} events this session.</>
          : <>MLflow monitoring is off: {m.mlflow.error ?? "disabled in configs/config.yaml (serving.monitoring)"}.</>}
        {m.mlflow.run_id && m.mlflow.error && <> Last logging error: {m.mlflow.error}.</>}
      </p>

      <div className="figures">
        <div className="figure"><b>{m.cases}</b><span>images read</span></div>
        <div className="figure"><b>{sec(m.latency.predict_p50)}</b><span>median read, p95 {sec(m.latency.predict_p95)}</span></div>
        <div className="figure"><b>{sec(m.latency.report_p50)}</b><span>median draft report, p95 {sec(m.latency.report_p95)}</span></div>
        <div className="figure"><b>{m.findings_per_image.mean?.toFixed(1) ?? "n/a"}</b><span>findings to review per image</span></div>
        <div className="figure"><b>{share(m.rag.refusal_rate)}</b><span>reference questions declined</span></div>
      </div>

      <section className="section">
        <div style={{ display: "flex", alignItems: "flex-end", gap: "1rem", flexWrap: "wrap" }}>
          <div style={{ flex: 1 }}>
            <h2 style={{ margin: 0, fontSize: "var(--t1)" }}>Flag rates compared with the test set</h2>
            <p className="sub" style={{ margin: "0.2rem 0 0" }}>
              A model that flags a finding much more or less often than at test time is probably seeing different images
              (another scanner, view, population or file format). This is the drift signal.
            </p>
          </div>
          <div className="seg" role="group" aria-label="Call type">
            <button aria-pressed={kind === "positive"} onClick={() => setKind("positive")}>Flagged</button>
            <button aria-pressed={kind === "uncertain"} onClick={() => setKind("uncertain")}>Uncertain</button>
          </div>
        </div>
        {!m.drift.enough_cases && m.cases > 0 && (
          <p className="warnbox" style={{ margin: "0.9rem 0" }}>
            Only {m.cases} images so far. Rates become meaningful after about {m.drift.min_cases}.
          </p>
        )}
        {m.drift.enough_cases && m.drift.labels_over_2x.length > 0 && (
          <p className="warnbox" style={{ margin: "0.9rem 0" }}>
            More than twice the test-set rate: {m.drift.labels_over_2x.map(label).join(", ")}. Check that the images are frontal chest X-rays like NIH ChestX-ray14.
          </p>
        )}
        <div style={{ marginTop: "1rem" }}>
          {rates.length ? <RateDots rows={rates} title={kind === "positive" ? "Share of images flagged" : "Share of images uncertain"} />
            : <p className="note">No images read yet.</p>}
        </div>
      </section>

      <div className="split section">
        <section>
          <h2>Images read per day</h2>
          <p className="sub">Last 30 days with activity.</p>
          {m.per_day.length ? (
            <Columns unit="images" ariaLabel="Images read per day"
              data={m.per_day.map((d) => ({ key: d.day, label: new Date(d.day).toLocaleDateString(undefined, { day: "numeric", month: "short" }), value: d.cases }))} />
          ) : <p className="note">No reads yet.</p>}
        </section>
        <section>
          <h2>Findings to review per image</h2>
          <p className="sub">Flagged plus uncertain. On the test set the band gave about 1.4 uncertain focus findings per image.</p>
          <Columns unit="images" ariaLabel="Images by number of findings to review" height={150}
            data={[0, 1, 2, 3, 4, 5, 6].map((k) => ({ key: String(k), label: k === 6 ? "6+" : String(k), value: hist[String(k)] ?? 0 }))} />
        </section>
      </div>

      <div className="split section">
        <section>
          <h2>Draft reports</h2>
          <p className="sub">{m.reports.ready} drafts. How each one was produced.</p>
          <HBars unit="drafts" ariaLabel="Draft reports by source"
            data={Object.entries(m.reports.sources).map(([k, v]) => ({ label: SOURCE[k] ?? k, value: v }))} />
          <h3 style={{ fontSize: "var(--t0)", margin: "1.5rem 0 0.2rem" }}>Problems caught in first drafts</h3>
          <p className="sub">Guardrail checks that failed before the corrected draft was shown.</p>
          <HBars unit="drafts" ariaLabel="Guardrail violations in first drafts"
            data={Object.entries(m.reports.violations_first).map(([k, v]) => ({ label: k.replace(/_/g, " "), value: v }))} />
        </section>
        <section>
          <h2>Radiologist review</h2>
          <p className="sub">{m.reviews.total} drafts reviewed, approval rate {share(m.reviews.approval_rate)}.</p>
          <DecisionBar decisions={m.reviews.decisions} />
          <h3 style={{ fontSize: "var(--t0)", margin: "1.5rem 0 0.2rem" }}>How much edited drafts were changed</h3>
          <p className="sub">Share of the text rewritten (1 minus text similarity). Mean {share(m.reviews.edit_ratio_mean)}.</p>
          {m.reviews.edit_ratios.length ? <Columns unit="drafts" ariaLabel="Edited drafts by share of text changed" height={140} data={edits} />
            : <p className="note">No edited drafts yet.</p>}
        </section>
      </div>
    </div>
  );
}
