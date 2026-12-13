// Clinical presentation of the model output: overlapping labels grouped into the findings a
// radiologist would write, a likelihood word first, the probability second, always next to how
// unusual it is compared with a typical chest X-ray (the NIH rate of that label).
import { CaseRecord, Finding, Status } from "./api";

export type Word = "Likely" | "Possible" | "Not suggested";
export const WORD: Record<Status, Word> = { positive: "Likely", uncertain: "Possible", negative: "Not suggested" };
const RANK: Record<Status, number> = { positive: 2, uncertain: 1, negative: 0 };

export const NAME: Record<string, string> = {
  Atelectasis: "Atelectasis", Cardiomegaly: "Cardiomegaly", Effusion: "Pleural effusion", Infiltration: "Infiltrate",
  Mass: "Mass", Nodule: "Nodule", Pneumonia: "Pneumonia", Pneumothorax: "Pneumothorax", Consolidation: "Consolidation",
  Edema: "Pulmonary edema", Emphysema: "Emphysema", Fibrosis: "Fibrosis", Pleural_Thickening: "Pleural thickening",
  Hernia: "Hiatal hernia", Lung_Opacity: "Lung opacity",
};

interface GroupDef { id: string; name: string; members: string[]; note: string }

export const GROUPS: GroupDef[] = [
  { id: "airspace", name: "Airspace opacity", members: ["Lung_Opacity", "Consolidation", "Infiltration", "Pneumonia"],
    note: "Pattern compatible with pneumonia or another cause of consolidation. The radiograph alone cannot tell them apart: correlate clinically." },
  { id: "effusion", name: "Pleural effusion", members: ["Effusion"],
    note: "Fluid first blunts the costophrenic angle on an upright film." },
  { id: "nodule", name: "Nodule or mass", members: ["Nodule", "Mass"],
    note: "A focal opacity. Compare with prior imaging; CT characterises it best." },
  { id: "cardio", name: "Cardiomegaly", members: ["Cardiomegaly"],
    note: "Heart size is overestimated on AP films; check the projection." },
  { id: "edema", name: "Pulmonary edema", members: ["Edema"],
    note: "Look for upper-lobe diversion, interstitial lines and perihilar haze." },
  { id: "atelectasis", name: "Atelectasis", members: ["Atelectasis"],
    note: "Volume loss, often alongside an effusion or an obstruction." },
  { id: "pneumothorax", name: "Pneumothorax", members: ["Pneumothorax"],
    note: "Look for a visceral pleural line with no lung markings beyond it." },
  { id: "emphysema", name: "Emphysema", members: ["Emphysema"],
    note: "Hyperinflation with flattened hemidiaphragms." },
  { id: "fibrosis", name: "Fibrosis", members: ["Fibrosis"],
    note: "Reticular opacities, often peripheral and basal." },
  { id: "thickening", name: "Pleural thickening", members: ["Pleural_Thickening"],
    note: "Pleural thickening or plaque along the chest wall." },
  { id: "hernia", name: "Hiatal hernia", members: ["Hernia"],
    note: "Retrocardiac opacity, sometimes with an air-fluid level." },
];

export interface Member extends Finding { name: string; ratio: number | null }
export interface Group {
  id: string;
  name: string;
  note: string;
  status: Status;
  word: Word;
  driver: Member;           // the member that sets the group's status and headline probability
  members: Member[];
  region: string | null;    // where the AI looked, in anatomical terms
  mapLabel: string | null;  // label whose attention map is shown for this group
  peak: [number, number] | null;
}

// "bilateral, middle zone" -> "middle zones of both lungs"; "central, lower zone" -> "central lower chest"
export function regionText(r: string | null): string | null {
  if (!r) return null;
  const m = r.match(/^(bilateral|central|left|right),?\s+(upper|middle|lower)\s+zone$/i);
  if (!m) return r;
  const [, side, zone] = m;
  if (side.toLowerCase() === "bilateral") return `${zone} zones of both lungs`;
  if (side.toLowerCase() === "central") return `central ${zone} chest`;
  return `${side} ${zone} zone`;
}

const ratioOf = (f: Finding) => (f.prevalence ? f.probability / f.prevalence : null);

export function groupFindings(c: CaseRecord): Group[] {
  const byLabel = new Map(c.findings.map((f) => [f.label, f]));
  const regions = new Map([...c.case.positive, ...c.case.uncertain, ...c.case.negative_focus].map((f) => [f.label, f.attention_region]));
  const order = (a: Member, b: Member) => RANK[b.status] - RANK[a.status] || (b.ratio ?? b.probability) - (a.ratio ?? a.probability);
  const groups: Group[] = [];
  for (const g of GROUPS) {
    const members = g.members.filter((l) => byLabel.has(l))
      .map((l) => ({ ...byLabel.get(l)!, name: NAME[l] ?? l, ratio: ratioOf(byLabel.get(l)!) }));
    if (!members.length) continue;
    const ranked = [...members].sort(order);
    const driver = ranked[0];
    const withMap = ranked.find((m) => c.heatmaps.includes(m.label)) ?? null;
    groups.push({
      id: g.id, name: g.name, note: g.note, status: driver.status, word: WORD[driver.status], driver,
      members: [...members].sort((a, b) => b.probability - a.probability),
      region: regionText((withMap && regions.get(withMap.label)) || regions.get(driver.label) || null),
      mapLabel: withMap?.label ?? null, peak: withMap?.peak ?? null,
    });
  }
  return groups.sort((a, b) => RANK[b.status] - RANK[a.status] || (b.driver.ratio ?? 0) - (a.driver.ratio ?? 0));
}

export const pctText = (p: number) => (p < 0.01 ? `${(p * 100).toFixed(1)}%` : `${Math.round(p * 100)}%`);
export const ratioText = (r: number | null) =>
  r == null || r < 1.5 ? null : `${r >= 10 ? Math.round(r) : r.toFixed(1)}× a typical X-ray`;
export const STATUS_COLOR: Record<Status, string> = { positive: "#ff9a8b", uncertain: "#ffd27a", negative: "#6fd3a8" };
