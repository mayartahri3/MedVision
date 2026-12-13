// Small SVG chart kit: one petrol series, grey dashed references, status colours only for status.
// Every mark has a hover tooltip; every chart has a table view.
import { MouseEvent, ReactNode, useEffect, useRef, useState } from "react";

const PETROL = "#0f5c6e";
const REF = "#7b8994";
const STATUS: Record<string, string> = { approved: "#24876a", edited: "#0f5c6e", rejected: "#c4362b" };

function useTip() {
  const ref = useRef<HTMLDivElement>(null);
  const [tip, setTip] = useState<{ x: number; y: number; content: ReactNode } | null>(null);
  const [width, setWidth] = useState(560);
  useEffect(() => {
    // measure the real width so the SVG is drawn 1:1 and text keeps its CSS size
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(300, Math.round(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const show = (e: MouseEvent, content: ReactNode) => {
    const r = ref.current?.getBoundingClientRect();
    if (r) setTip({ x: e.clientX - r.left, y: e.clientY - r.top, content });
  };
  const node = tip ? <div className="tip" style={{ left: tip.x, top: tip.y }}>{tip.content}</div> : null;
  return { ref, show, hide: () => setTip(null), node, width };
}

function TableView({ head, rows }: { head: string[]; rows: (string | number)[][] }) {
  return (
    <details className="tableview">
      <summary>Show as table</summary>
      <div className="table-wrap">
        <table className="data">
          <thead><tr>{head.map((h, i) => <th key={h} className={i ? "num" : ""}>{h}</th>)}</tr></thead>
          <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} className={j ? "num" : ""}>{c}</td>)}</tr>)}</tbody>
        </table>
      </div>
    </details>
  );
}

const pctTxt = (v: number | null | undefined) =>
  v == null ? "n/a" : v > 0 && v < 0.1 ? `${(v * 100).toFixed(1)}%` : `${Math.round(v * 100)}%`;
const niceMax = (v: number) => {
  if (v <= 0) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  return [1, 2, 2.5, 5, 10].map((m) => m * p).find((m) => m >= v)!;
};

/** Per-label rows: observed share (petrol dot) vs test-set share (grey dashed tick). */
export function RateDots({ rows, title }: {
  rows: { label: string; observed: number; expected: number | null; note?: string }[]; title: string;
}) {
  const t = useTip();
  const W = t.width, L = 150, R = 56, H = 26;
  const max = niceMax(Math.max(0.05, ...rows.map((r) => Math.max(r.observed, r.expected ?? 0))));
  const x = (v: number) => L + (v / max) * (W - L - R);
  const ticks = [0, max / 4, max / 2, (3 * max) / 4, max];
  return (
    <div className="chart" ref={t.ref}>
      <div className="chart-legend" aria-hidden>
        <span><i style={{ width: 9, height: 9, borderRadius: 9, background: PETROL }} />{title}</span>
        <span><i style={{ width: 0, height: 12, borderLeft: `1.5px dashed ${REF}` }} />Rate on the test set</span>
      </div>
      <svg viewBox={`0 0 ${W} ${rows.length * H + 22}`} role="img" aria-label={`${title} compared with the test set, per finding`}>
        <g className="grid">{ticks.map((v) => <line key={v} x1={x(v)} x2={x(v)} y1={0} y2={rows.length * H} />)}</g>
        {rows.map((r, i) => {
          const y = i * H + H / 2;
          return (
            <g key={r.label} className="row"
              onMouseMove={(e) => t.show(e, <><b>{r.label}</b><br />Observed {pctTxt(r.observed)}, test set {pctTxt(r.expected)}
                {r.expected ? <><br />{(r.observed / r.expected).toFixed(1)}× the test-set rate</> : null}{r.note ? <><br />{r.note}</> : null}</>)}
              onMouseLeave={t.hide}>
              <rect className="band-bg" x={0} y={i * H} width={W} height={H} fill="transparent" />
              <text x={L - 10} y={y + 4} textAnchor="end" className="label">{r.label}</text>
              {r.expected != null && (
                <line x1={x(r.expected)} x2={x(r.expected)} y1={y - 8} y2={y + 8} stroke={REF} strokeWidth={1.5} strokeDasharray="4 3" />
              )}
              {r.expected != null && (
                <line x1={x(Math.min(r.expected, r.observed))} x2={x(Math.max(r.expected, r.observed))} y1={y} y2={y}
                  stroke={PETROL} strokeOpacity={0.25} strokeWidth={2} />
              )}
              <circle cx={x(r.observed)} cy={y} r={5} fill={PETROL} stroke="#fff" strokeWidth={2} className="mark" />
              <text x={W - R + 8} y={y + 4} className="value">{pctTxt(r.observed)}</text>
            </g>
          );
        })}
        <g className="axis">
          {ticks.map((v) => <text key={v} x={x(v)} y={rows.length * H + 16} textAnchor="middle">{pctTxt(v)}</text>)}
        </g>
      </svg>
      {t.node}
      <TableView head={["Finding", "Observed", "Test set"]} rows={rows.map((r) => [r.label, pctTxt(r.observed), pctTxt(r.expected)])} />
    </div>
  );
}

/** Columns over categories (days, bins). Single series; the largest value is labelled. */
export function Columns({ data, unit, ariaLabel, height = 150 }: {
  data: { key: string; label: string; value: number }[]; unit: string; ariaLabel: string; height?: number;
}) {
  const t = useTip();
  const W = t.width, B = 22, T = 16;
  const max = niceMax(Math.max(1, ...data.map((d) => d.value)));
  const slot = (W - 30) / Math.max(data.length, 1);
  const bw = Math.min(24, slot * 0.6);
  const y = (v: number) => T + (1 - v / max) * (height - B - T);
  const top = data.reduce((a, d) => (d.value > a.value ? d : a), data[0] ?? { key: "", label: "", value: 0 });
  const every = Math.ceil(data.length / 8);
  return (
    <div className="chart" ref={t.ref}>
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={ariaLabel}>
        <g className="grid">{[0, max / 2, max].map((v) => <line key={v} x1={30} x2={W} y1={y(v)} y2={y(v)} />)}</g>
        <g className="axis">{[0, max / 2, max].map((v) => <text key={v} x={24} y={y(v) + 4} textAnchor="end">{Math.round(v)}</text>)}</g>
        {data.map((d, i) => {
          const cx = 30 + slot * i + slot / 2;
          const h = Math.max(0, height - B - y(d.value));
          const r = Math.min(4, h);
          return (
            <g key={d.key} onMouseMove={(e) => t.show(e, <><b>{d.label}</b><br />{d.value} {unit}</>)} onMouseLeave={t.hide}>
              <rect className="hit" x={cx - slot / 2} y={T} width={slot} height={height - B - T} />
              {h > 0 && (
                <path className="mark" fill={PETROL}
                  d={`M${cx - bw / 2},${height - B} V${y(d.value) + r} q0,-${r} ${r},-${r} H${cx + bw / 2 - r} q${r},0 ${r},${r} V${height - B} Z`} />
              )}
              {d.key === top.key && d.value > 0 && <text x={cx} y={y(d.value) - 5} textAnchor="middle" className="value">{d.value}</text>}
              {i % every === 0 && <text x={cx} y={height - 6} textAnchor="middle">{d.label}</text>}
            </g>
          );
        })}
      </svg>
      {t.node}
      <TableView head={["", unit]} rows={data.map((d) => [d.label, d.value])} />
    </div>
  );
}

/** Horizontal bars with the value at the tip. */
export function HBars({ data, unit, ariaLabel }: { data: { label: string; value: number; note?: string }[]; unit: string; ariaLabel: string }) {
  const t = useTip();
  const W = t.width, L = 190, R = 48, H = 26;
  const max = niceMax(Math.max(1, ...data.map((d) => d.value)));
  if (!data.length) return <p className="note">Nothing recorded yet.</p>;
  return (
    <div className="chart" ref={t.ref}>
      <svg viewBox={`0 0 ${W} ${data.length * H}`} role="img" aria-label={ariaLabel}>
        {data.map((d, i) => {
          const w = ((W - L - R) * d.value) / max;
          const y = i * H + 6, bh = 14, r = Math.min(4, w);
          return (
            <g key={d.label} onMouseMove={(e) => t.show(e, <><b>{d.label}</b><br />{d.value} {unit}{d.note ? <><br />{d.note}</> : null}</>)} onMouseLeave={t.hide}>
              <rect className="hit" x={0} y={i * H} width={W} height={H} />
              <text x={L - 10} y={y + 11} textAnchor="end" className="label">{d.label}</text>
              {w > 0 && <path className="mark" fill={PETROL} d={`M${L},${y} H${L + w - r} q${r},0 ${r},${r} V${y + bh - r} q0,${r} -${r},${r} H${L} Z`} />}
              <text x={L + w + 6} y={y + 11} className="value">{d.value}</text>
            </g>
          );
        })}
      </svg>
      {t.node}
    </div>
  );
}

/** Review outcomes as one segmented bar (status colours, 2px gaps, legend + labels). */
export function DecisionBar({ decisions }: { decisions: Record<string, number> }) {
  const t = useTip();
  const order = ["approved", "edited", "rejected"];
  const total = order.reduce((a, k) => a + (decisions[k] ?? 0), 0);
  const names: Record<string, string> = { approved: "Approved as drafted", edited: "Edited, then signed off", rejected: "Rejected" };
  if (!total) return <p className="note">No reviews yet. Approve, edit or reject a draft report to see outcomes here.</p>;
  let x = 0;
  const W = t.width;
  return (
    <div className="chart" ref={t.ref}>
      <div className="chart-legend">
        {order.map((k) => (
          <span key={k}><i style={{ width: 10, height: 10, borderRadius: 2, background: STATUS[k] }} />{names[k]} {decisions[k] ?? 0}</span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} 22`} role="img" aria-label="Review outcomes">
        {order.map((k) => {
          const n = decisions[k] ?? 0;
          if (!n) return null;
          const w = (W * n) / total;
          const el = (
            <rect key={k} x={x + (x ? 1 : 0)} y={0} width={Math.max(0, w - (x ? 2 : 0))} height={22} rx={3} fill={STATUS[k]}
              onMouseMove={(e) => t.show(e, <><b>{names[k]}</b><br />{n} of {total} ({pctTxt(n / total)})</>)} onMouseLeave={t.hide} />
          );
          x += w;
          return el;
        })}
      </svg>
      {t.node}
    </div>
  );
}

/** AUROC per label: dot + 95% CI whisker, mean as a dashed reference line. */
export function AurocCI({ rows, mean }: {
  rows: { label: string; auroc: number | null; lo: number | null; hi: number | null; flag?: string }[]; mean: number | null;
}) {
  const t = useTip();
  const minSeen = Math.min(0.5, ...rows.flatMap((r) => [r.lo ?? 1, r.auroc ?? 1]));
  const W = t.width, L = 150, R = 56, H = 26, lo0 = Math.floor(minSeen * 10) / 10, hi0 = 1;
  const x = (v: number) => L + ((Math.max(lo0, Math.min(hi0, v)) - lo0) / (hi0 - lo0)) * (W - L - R);
  const ticks = Array.from({ length: Math.round((hi0 - lo0) * 10) + 1 }, (_, i) => +(lo0 + i / 10).toFixed(1));
  const n = rows.length;
  return (
    <div className="chart" ref={t.ref}>
      <svg viewBox={`0 0 ${W} ${n * H + 34}`} role="img" aria-label="Test AUROC per finding with 95% confidence interval">
        <g className="grid">{ticks.map((v) => <line key={v} x1={x(v)} x2={x(v)} y1={14} y2={n * H + 14} />)}</g>
        {mean != null && (
          <g>
            <line x1={x(mean)} x2={x(mean)} y1={8} y2={n * H + 14} stroke={REF} strokeWidth={1.5} strokeDasharray="6 4" />
            <text x={x(mean)} y={6} textAnchor="middle">mean {mean.toFixed(3)}</text>
          </g>
        )}
        {rows.map((r, i) => {
          const y = 14 + i * H + H / 2;
          return (
            <g key={r.label} className="row" onMouseLeave={t.hide}
              onMouseMove={(e) => t.show(e, <><b>{r.label}</b><br />AUROC {r.auroc?.toFixed(3) ?? "n/a"}
                {r.lo != null && r.hi != null ? <><br />95% CI {r.lo.toFixed(3)} to {r.hi.toFixed(3)}</> : null}{r.flag ? <><br />{r.flag}</> : null}</>)}>
              <rect className="band-bg" x={0} y={14 + i * H} width={W} height={H} fill="transparent" />
              <text x={L - 10} y={y + 4} textAnchor="end" className="label">{r.label}{r.flag ? " *" : ""}</text>
              {r.lo != null && r.hi != null && <line x1={x(r.lo)} x2={x(r.hi)} y1={y} y2={y} stroke={PETROL} strokeOpacity={0.45} strokeWidth={2} strokeLinecap="round" />}
              {r.auroc != null && <circle cx={x(r.auroc)} cy={y} r={5} fill={PETROL} stroke="#fff" strokeWidth={2} />}
              <text x={W - R + 8} y={y + 4} className="value">{r.auroc?.toFixed(3) ?? "n/a"}</text>
            </g>
          );
        })}
        <g className="axis">{ticks.map((v) => <text key={v} x={x(v)} y={n * H + 30} textAnchor="middle">{v.toFixed(1)}</text>)}</g>
      </svg>
      {t.node}
      <TableView head={["Finding", "AUROC", "CI low", "CI high"]}
        rows={rows.map((r) => [r.label, r.auroc?.toFixed(3) ?? "n/a", r.lo?.toFixed(3) ?? "n/a", r.hi?.toFixed(3) ?? "n/a"])} />
    </div>
  );
}
