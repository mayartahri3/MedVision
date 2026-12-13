import { useEffect, useState } from "react";
import { fmt, label, modeName, share } from "../api";
import { useInfo } from "../App";
import { AurocCI } from "../components/charts";

export default function ModelsPage() {
  const info = useInfo();
  const modes = info ? Object.keys(info.modes) : [];
  const [mode, setMode] = useState("");
  useEffect(() => { if (!mode && modes.length) setMode(info?.default_mode ?? modes[0]); }, [info]); // eslint-disable-line
  const m = info?.modes[mode];

  if (info && !modes.length)
    return <div className="page"><h1>Models</h1><p className="empty">No model is installed. Run <code>python scripts/fetch_serving_models.py</code>.</p></div>;

  const nih = m?.per_label.filter((r) => r.label !== "Lung_Opacity") ?? [];
  const sorted = [...(m?.per_label ?? [])].sort((a, b) => (b.auroc ?? 0) - (a.auroc ?? 0));
  const mean = nih.length ? nih.reduce((a, r) => a + (r.auroc ?? 0), 0) / nih.length : null;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Models</h1>
          <p>What the app serves, where it comes from in MLflow, and how it performed on the NIH ChestX-ray14 test set.</p>
        </div>
        <span className="spacer" />
        {modes.length > 1 && (
          <div className="seg" role="group" aria-label="Model">
            {modes.map((x) => <button key={x} aria-pressed={x === mode} onClick={() => setMode(x)}>{modeName(x)}</button>)}
          </div>
        )}
      </header>

      {m && (
        <>
          <div className="champion">
            <div>
              {m.registry ? <span className="chip brand">{m.registry.name} v{m.registry.version}, alias @{m.registry.alias}</span>
                : <span className="chip">not registered, loaded from run</span>}
            </div>
            <div>
              <h2>{m.name}</h2>
              <div className="members">
                {m.members.length > 1 ? `Ensemble of ${m.members.length} networks: ${m.members.join(", ")}` : `Single network: ${m.members[0]}`}
              </div>
            </div>
            <div className="big"><b>{fmt(m.test_auroc)}</b><span>test mean AUROC, 14 findings</span></div>
          </div>

          <div className="split3 section">
            <section>
              <h2 style={{ fontSize: "var(--t0)", margin: 0 }}>Validation AUROC</h2>
              <p className="note">{fmt(m.val_auroc)}. Used to choose the model, so the test set stays untouched.</p>
            </section>
            <section>
              <h2 style={{ fontSize: "var(--t0)", margin: 0 }}>Decision band</h2>
              <p className="note">
                Below t_low ({share(info?.band.sensitivity)} sensitivity) a finding is negative, above t_high
                ({share(info?.band.specificity)} specificity) it is flagged, in between it is uncertain. Fitted on validation.
              </p>
            </section>
            <section>
              <h2 style={{ fontSize: "var(--t0)", margin: 0 }}>Lineage</h2>
              <p className="note">
                {m.registry ? <>Served from <code>{m.registry.uri}</code>. </> : null}
                Source MLflow run <code>{m.run_id?.slice(0, 12) ?? "n/a"}</code> holds its training curves, evaluation and figures.
              </p>
            </section>
          </div>

          <section className="section">
            <h2>AUROC per finding</h2>
            <p className="sub">Dot = test AUROC, line = 95% confidence interval from a patient-level bootstrap. * = fewer than 100 positive validation cases, so its thresholds are less stable.</p>
            <AurocCI mean={mean} rows={sorted.map((r) => ({ label: label(r.label), auroc: r.auroc, lo: r.auroc_ci_low, hi: r.auroc_ci_high,
              flag: r.low_support ? "Few validation positives" : undefined }))} />
          </section>

          <section className="section">
            <h2>Operating points</h2>
            <p className="sub">
              What each call means on the test set. Flagged = above t_high. Not dismissed = share of real cases that are not called negative.
            </p>
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr>
                    <th>Finding</th><th className="num">Positives</th><th className="num">AUROC</th><th className="num">Sensitivity</th>
                    <th className="num">Specificity</th><th className="num">PPV</th><th className="num">Not dismissed</th>
                    <th className="num">NPV</th><th className="num">Uncertain</th><th className="num">ECE</th><th />
                  </tr>
                </thead>
                <tbody>
                  {m.per_label.map((r) => (
                    <tr key={r.label}>
                      <td><b>{label(r.label)}</b></td>
                      <td className="num">{r.n_pos ?? "n/a"}</td>
                      <td className="num">{fmt(r.auroc)}</td>
                      <td className="num">{share(r.sens_positive)}</td>
                      <td className="num">{share(r.spec_positive)}</td>
                      <td className="num">{share(r.ppv_positive)}</td>
                      <td className="num">{share(r.sens_not_negative)}</td>
                      <td className="num">{share(r.npv_negative)}</td>
                      <td className="num">{share(r.pct_uncertain)}</td>
                      <td className="num">{fmt(r.ece_calibrated)}</td>
                      <td>{r.low_support && <span className="chip unsure">few cases</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="section">
            <h2>Promoting a new model</h2>
            <p className="sub">
              Register a candidate with <code>python scripts/register_models.py --ensemble &lt;experiment&gt; --alias challenger</code>,
              compare it here, then move the <code>champion</code> alias to it in MLflow and run
              <code> python scripts/fetch_serving_models.py</code>. Rolling back is moving the alias back.
            </p>
          </section>
        </>
      )}
    </div>
  );
}
