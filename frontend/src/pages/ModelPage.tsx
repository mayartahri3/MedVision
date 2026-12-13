import { useEffect, useState } from "react";
import { api, ModelInfo, Stats } from "../api";

const rate = (v: number | null) => (v == null ? "n/a" : v < 0.1 ? `${(v * 100).toFixed(1)}%` : `${Math.round(v * 100)}%`);

export default function ModelPage({ info }: { info: ModelInfo | null }) {
  const [stats, setStats] = useState<Stats | null>(null);
  useEffect(() => { api.stats().then(setStats).catch(() => {}); }, []);

  return (
    <div className="page">
      <h1>Model and feedback</h1>
      <p className="lead">What is running on this server, and how radiologists have judged its draft reports so far.</p>

      <div className="facts">
        {info && Object.entries(info.modes).map(([mode, m]) => (
          <section key={mode}>
            <h2>{mode === "ensemble" ? "Ensemble mode" : "Fast mode"}</h2>
            <dl>
              <dt>Networks</dt><dd>{m.members.join(", ")}</dd>
              <dt>Test AUROC</dt><dd>{m.test_auroc?.toFixed(3) ?? "n/a"}</dd>
              <dt>Validation AUROC</dt><dd>{m.val_auroc?.toFixed(3) ?? "n/a"}</dd>
            </dl>
          </section>
        ))}
        {info && (
          <section>
            <h2>Language and references</h2>
            <dl>
              <dt>Report model</dt><dd>{info.llm.model} ({info.llm.provider})</dd>
              <dt>Status</dt><dd>{info.llm.available ? "available" : `unavailable, template reports only`}</dd>
              <dt>Reference library</dt>
              <dd>{info.knowledge_base.available ? `${info.knowledge_base.n_docs} documents, ${info.knowledge_base.n_chunks} passages` : "not built"}</dd>
            </dl>
          </section>
        )}
      </div>

      <h2>Radiologist feedback</h2>
      {stats && (
        <div className="facts">
          <section><div className="figure">{stats.reviewed} / {stats.cases}</div>images reviewed</section>
          <section><div className="figure">{rate(stats.approval_rate)}</div>drafts approved without changes</section>
          <section><div className="figure">{rate(stats.mean_edit_ratio)}</div>of the text changed, on average, in edited drafts</section>
          <section>
            <div className="figure">{stats.decisions.rejected}</div>drafts rejected · {stats.questions} reference questions asked
          </section>
        </div>
      )}
      <p><a className="btn" href="/api/feedback.csv" download>Download the feedback as CSV</a></p>

      <h2>Intended use</h2>
      <p className="lead">
        Research prototype trained on NIH ChestX-ray14, whose labels were text-mined from reports and are noisy.
        It has not been validated on external data or cleared as a medical device. Use it to study AI-assisted
        reading, never to make clinical decisions. {info?.disclaimer}
      </p>
    </div>
  );
}
