import { useState } from "react";
import { Pointer } from "lucide-react";
import { CaseRecord } from "../api";
import { Group, NAME, pctText, ratioText, STATUS_COLOR } from "../clinical";

interface Props { c: CaseRecord; groups: Group[]; selected: string | null; onSelect: (id: string) => void; onReport: () => void }

function Card({ g, on, onSelect }: { g: Group; on: boolean; onSelect: (id: string) => void }) {
  const multi = g.members.length > 1;
  return (
    <button className="mv-find" aria-pressed={on} onClick={() => onSelect(g.id)} style={{ ["--c" as string]: STATUS_COLOR[g.status] }}>
      <span className="d" />
      <span className="n"><b>{g.name}</b><span>{g.region ? `AI focus: ${g.region}` : "No focus map for this finding"}</span></span>
      <span className="p"><b>{g.word}</b><span>{pctText(g.driver.probability)}</span>
        {g.status !== "negative" && g.driver.ratio != null && g.driver.ratio >= 1.5 && (
          <small>{g.driver.ratio >= 10 ? Math.round(g.driver.ratio) : g.driver.ratio.toFixed(1)}× typical</small>
        )}</span>
      {on && (
        <span className="mv-detail">
          {(multi ? g.members : [g.driver]).map((m) => (
            <span className="m" key={m.label}>
              <span>{m.name} {m.status !== "negative" && multi && <small>({m.status === "positive" ? "likely" : "possible"})</small>}</span>
              <span>{pctText(m.probability)}{ratioText(m.ratio) && <small>, {ratioText(m.ratio)}</small>}</span>
            </span>
          ))}
          <p>{g.note}</p>
          {g.driver.low_support && <p>Few examples of this finding were available to set its thresholds, so treat it with extra caution.</p>}
        </span>
      )}
    </button>
  );
}

export default function FindingsTab({ c, groups, selected, onSelect, onReport }: Props) {
  const [all, setAll] = useState(false);
  const likely = groups.filter((g) => g.status === "positive");
  const possible = groups.filter((g) => g.status === "uncertain");
  const quiet = groups.filter((g) => g.status === "negative");
  const quietLabels = c.findings.filter((f) => f.status === "negative").sort((a, b) => b.probability - a.probability);

  return (
    <>
      <div className="mv-scroll">
        <div className="mv-hint"><Pointer aria-hidden /><span>Press a finding to see where the AI looked on the image.</span></div>
        {likely.length > 0 && <div className="mv-gtitle" style={{ color: STATUS_COLOR.positive }}>Likely</div>}
        {likely.map((g) => <Card key={g.id} g={g} on={selected === g.id} onSelect={onSelect} />)}
        {possible.length > 0 && <div className="mv-gtitle" style={{ color: STATUS_COLOR.uncertain }}>Possible, needs your judgement</div>}
        {possible.map((g) => <Card key={g.id} g={g} on={selected === g.id} onSelect={onSelect} />)}
        {!likely.length && !possible.length && (
          <div className="mv-decision approved">The AI does not suggest any of the {groups.length} findings it looks for. Review the image as usual.</div>
        )}
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, padding: "6px 4px 0" }}>
          <span className="mv-gtitle" style={{ color: STATUS_COLOR.negative, padding: 0 }}>Not suggested, {quiet.length} findings</span>
          <button className="mv-small" onClick={() => setAll(!all)} aria-expanded={all}>{all ? "Hide" : "Show all"}</button>
        </div>
        {all && (
          <div className="mv-others">
            {quietLabels.map((f) => <span key={f.label}>{NAME[f.label] ?? f.label}<small>{pctText(f.probability)}</small></span>)}
          </div>
        )}
      </div>
      <div style={{ display: "grid", gap: 8, paddingTop: 4 }}>
        {c.report_status === "pending" ? (
          <div className="mv-status"><span className="mv-pulse" />Writing the draft report from these findings…</div>
        ) : c.report_status === "failed" ? (
          <div className="mv-muted">The draft report could not be written. Open the Report tab to try again.</div>
        ) : (
          <div className="mv-muted">{c.reviews.length ? "Report reviewed." : "Draft report ready. Check every line before signing."}</div>
        )}
        <button className="mv-cta" onClick={onReport} disabled={c.report_status === "pending"}>
          {c.reviews.length ? "Open the report" : "Review and sign report"}
        </button>
      </div>
    </>
  );
}
