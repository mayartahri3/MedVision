import { Eye } from "lucide-react";
import { CaseRecord, Finding, pct, termOf } from "../api";

interface Props { c: CaseRecord; selected: string | null; onSelect: (label: string) => void }

// Square-root axis: most thresholds sit at low probabilities, this keeps them readable.
const x = (p: number) => `${Math.sqrt(Math.max(0, Math.min(1, p))) * 100}%`;
const TICKS = [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1];

function Row({ c, f, selected, onSelect }: { c: CaseRecord; f: Finding; selected: boolean; onSelect: (l: string) => void }) {
  const cf = [...c.case.positive, ...c.case.uncertain, ...c.case.negative_focus].find((y) => y.label === f.label);
  const hasMap = c.heatmaps.includes(f.label);
  const word = f.status === "positive" ? "flagged" : f.status === "uncertain" ? "uncertain" : "not flagged";
  return (
    <button className={`finding ${f.status}${hasMap ? " clickable" : ""}${selected ? " selected" : ""}`}
      onClick={() => hasMap && onSelect(f.label)} aria-pressed={hasMap ? selected : undefined}
      aria-label={`${termOf(c, f.label)}, ${pct(f.probability)}, ${word}${hasMap ? ", show attention map" : ""}`}>
      <span className="name">{termOf(c, f.label)}{hasMap && <Eye aria-hidden />}</span>
      <span className="prob">{pct(f.probability)}</span>
      <span className="scale" aria-hidden="true">
        <span className="track" />
        <span className="zone" style={{ left: x(f.t_low), width: `calc(${x(f.t_high)} - ${x(f.t_low)})` }} />
        <span className="flagzone" style={{ left: x(f.t_high) }} />
        {f.prevalence != null && <span className="base" style={{ left: x(f.prevalence) }} />}
        <span className="dot" style={{ left: x(f.probability) }} />
      </span>
      <span className="meta">
        {f.prevalence != null && <span>baseline {pct(f.prevalence)}</span>}
        {cf?.times_baseline != null && f.status !== "negative" && <span>{cf.times_baseline}× baseline</span>}
        <span>band {pct(f.t_low)} to {pct(f.t_high)}</span>
        {cf?.attention_region && <span>{cf.attention_region}</span>}
        {f.low_support && <span className="chip unsure">few validation cases</span>}
        {cf?.reliability === "limited" && !f.low_support && <span className="chip">weak labels</span>}
      </span>
    </button>
  );
}

function Group({ title, note, children }: { title: string; note: string; children: React.ReactNode }) {
  return (
    <div className="fgroup">
      <h3>{title} <small>{note}</small><span className="rule" /></h3>
      {children}
    </div>
  );
}

export default function Findings({ c, selected, onSelect }: Props) {
  const by = (s: string) => c.findings.filter((f) => f.status === s).sort((a, b) => b.probability - a.probability);
  const pos = by("positive"), unc = by("uncertain"), neg = by("negative");
  const focus = new Set(c.case.negative_focus.map((f) => f.label));
  const row = (f: Finding) => <Row key={f.label} c={c} f={f} selected={selected === f.label} onSelect={onSelect} />;

  return (
    <>
      <div className="legend">
        <span><i className="z" />uncertain band</span>
        <span><i className="f" />flagged zone</span>
        <span><i className="b" />dataset baseline</span>
      </div>
      <div className="ticks" aria-hidden>{TICKS.map((t) => <span key={t} style={{ left: x(t) }}>{t === 0 ? "0" : `${t * 100}%`}</span>)}</div>

      <Group title="Flagged" note="above t_high, 90% specificity">
        {pos.length ? pos.map(row) : <p className="note" style={{ margin: "0.2rem 0.7rem" }}>No finding above its threshold.</p>}
      </Group>
      <Group title="Uncertain" note="inside the band, needs your judgement">
        {unc.length ? unc.map(row) : <p className="note" style={{ margin: "0.2rem 0.7rem" }}>None.</p>}
      </Group>
      <Group title="Not flagged" note="below t_low, 90% sensitivity">
        {neg.filter((f) => focus.has(f.label)).map(row)}
        <details className="more">
          <summary>{neg.filter((f) => !focus.has(f.label)).length} more findings below threshold</summary>
          {neg.filter((f) => !focus.has(f.label)).map(row)}
        </details>
      </Group>

      <div className="limits">
        <b>Limitations of this read</b>
        <ul>{c.case.limitations.map((l) => <li key={l}>{l}</li>)}</ul>
      </div>
    </>
  );
}
