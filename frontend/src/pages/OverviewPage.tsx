import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ScanLine } from "lucide-react";
import { api, CaseSummary, label, Monitoring, share } from "../api";
import { useInfo } from "../App";
import { Columns, DecisionBar } from "../components/charts";

export default function OverviewPage() {
  const info = useInfo();
  const [cases, setCases] = useState<CaseSummary[] | null>(null);
  const [mon, setMon] = useState<Monitoring | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.cases().then(setCases).catch((e) => setError(e.message));
    api.monitoring().then(setMon).catch(() => {});
  }, []);

  const waiting = (cases ?? []).filter((c) => c.report_status === "ready" && !c.decision);
  const today = new Date().toISOString().slice(0, 10);
  const readToday = mon?.per_day.find((d) => d.day === today)?.cases ?? 0;
  const ens = info?.modes.ensemble ?? (info?.default_mode ? info.modes[info.default_mode] : undefined);
  const fast = info?.modes.fast;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Overview</h1>
          <p>{new Date().toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long", year: "numeric" })}</p>
        </div>
        <span className="spacer" />
        <Link to="/read" className="btn primary"><ScanLine aria-hidden />Read an image</Link>
      </header>

      {error && <p className="error">{error}</p>}

      <div className="figures">
        <div className="figure"><b>{waiting.length}</b><span>drafts awaiting review</span></div>
        <div className="figure"><b>{readToday}</b><span>images read today</span></div>
        <div className="figure"><b>{mon?.cases ?? "…"}</b><span>images read in total</span></div>
        <div className="figure"><b>{share(mon?.reviews.approval_rate)}</b><span>drafts approved unchanged</span></div>
        <div className="figure"><b>{mon?.latency.predict_p50 != null ? `${mon.latency.predict_p50.toFixed(1)} s` : "n/a"}</b><span>median time to read an image</span></div>
      </div>

      <div className="split section">
        <section>
          <h2 style={{ fontSize: "var(--t1)", margin: "0 0 0.75rem" }}>Awaiting your review</h2>
          {cases && !waiting.length && (
            <p className="empty">Nothing waiting. <Link to="/read">Read a new image</Link> or open the <Link to="/worklist">worklist</Link>.</p>
          )}
          {waiting.length > 0 && (
            <ul className="queue">
              {waiting.slice(0, 8).map((c) => (
                <li key={c.id}>
                  <Link to={`/cases/${c.id}`}>
                    <img className="thumb" src={api.imageUrl(c.id)} alt="" loading="lazy" />
                    <div>
                      <div className="t">{c.filename}</div>
                      <div className="s">
                        {c.positive.map((l) => <span key={l} className="chip flag">{label(l)}</span>)}
                        {c.uncertain.length > 0 && <span className="chip unsure">{c.uncertain.length} uncertain</span>}
                        {!c.positive.length && !c.uncertain.length && <span className="chip ok">nothing flagged</span>}
                      </div>
                    </div>
                    <span className="note">{new Date(c.created_at).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" })}</span>
                  </Link>
                </li>
              ))}
            </ul>
          )}
          {waiting.length > 8 && <p className="note"><Link to="/worklist">{waiting.length - 8} more in the worklist</Link></p>}
        </section>

        <section>
          <h2 style={{ fontSize: "var(--t1)", margin: "0 0 0.75rem" }}>Running now</h2>
          <ul className="syslist">
            {ens && (
              <li>
                <span className="k">Main model</span>
                <span className="v">{ens.registry ? `${ens.registry.name} v${ens.registry.version}` : ens.name}</span>
                <span className="d">{ens.members.join(" + ")}{ens.test_auroc != null && `, test AUROC ${ens.test_auroc.toFixed(3)}`}
                  {ens.registry && `, alias @${ens.registry.alias}`}</span>
              </li>
            )}
            {fast && (
              <li>
                <span className="k">Fast model</span>
                <span className="v">{fast.registry ? `${fast.registry.name} v${fast.registry.version}` : fast.name}</span>
                <span className="d">{fast.members.join(" + ")}{fast.test_auroc != null && `, test AUROC ${fast.test_auroc.toFixed(3)}`}</span>
              </li>
            )}
            {info && (
              <li>
                <span className="k">Report writer</span>
                <span className="v">{info.llm.available ? info.llm.model : "template only"}</span>
                <span className="d">{info.llm.available ? `${info.llm.provider}, checked by guardrails before display` : info.llm.error}</span>
              </li>
            )}
            {info && (
              <li>
                <span className="k">Reference library</span>
                <span className="v">{info.knowledge_base.available ? `${info.knowledge_base.n_docs} documents` : "not built"}</span>
                <span className="d">{info.knowledge_base.available ? `${info.knowledge_base.n_chunks} passages, answers cite their source` : "run scripts/build_knowledge_base.py"}</span>
              </li>
            )}
            {mon && (
              <li>
                <span className="k">MLflow monitoring</span>
                <span className="v">{mon.mlflow.run_id ? `run ${mon.mlflow.run_id.slice(0, 8)}` : "off"}</span>
                <span className="d">{mon.mlflow.run_id ? `${mon.mlflow.experiment} on ${mon.mlflow.tracking}, ${mon.mlflow.events} events logged` : mon.mlflow.error ?? "disabled in config"}</span>
              </li>
            )}
          </ul>
        </section>
      </div>

      {mon && (
        <div className="split section">
          <section>
            <h2>Images read per day</h2>
            <p className="sub">Last 30 days with activity.</p>
            {mon.per_day.length ? (
              <Columns unit="images" ariaLabel="Images read per day"
                data={mon.per_day.map((d) => ({ key: d.day, label: new Date(d.day).toLocaleDateString(undefined, { day: "numeric", month: "short" }), value: d.cases }))} />
            ) : <p className="note">No reads yet.</p>}
          </section>
          <section>
            <h2>Radiologist decisions</h2>
            <p className="sub">Latest decision on each reviewed draft report.</p>
            <DecisionBar decisions={mon.reviews.decisions} />
            {mon.drift.labels_over_2x.length > 0 && (
              <p className="warnbox" style={{ marginTop: "1.25rem" }}>
                Flagged at more than twice the test-set rate: {mon.drift.labels_over_2x.map(label).join(", ")}.{" "}
                {mon.drift.enough_cases ? "" : `Based on fewer than ${mon.drift.min_cases} images, so treat it as an early signal. `}
                <Link to="/monitoring">See monitoring</Link>
              </p>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
