// Typed client for the FastAPI backend (same origin in production, proxied by Vite in development).

export type Status = "positive" | "uncertain" | "negative";

export interface Finding {
  label: string;
  probability: number;
  raw_probability: number;
  status: Status;
  t_low: number;
  t_high: number;
  low_support: boolean;
  prevalence: number | null;
  peak?: [number, number];
}

export interface CaseFinding {
  label: string;
  term: string;
  probability: number;
  baseline_rate: number | null;
  times_baseline: number | null;
  status: Status;
  attention_region: string | null;
  reliability: "standard" | "limited";
  low_support: boolean;
}

export interface Review {
  id: number;
  created_at: string;
  decision: "approved" | "edited" | "rejected";
  reviewer: string | null;
  comment: string | null;
  edit_ratio: number | null;
  final_report_md: string | null;
}

export interface Citation {
  n: number;
  doc_id: string;
  title: string;
  section: string;
  url: string;
  license: string;
  publisher: string;
  note: string | null;
}

export interface Answer {
  question: string;
  answer: string;
  citations: Citation[];
  refused: boolean;
  reason: string | null;
  latency_s: number;
}

export interface CaseRecord {
  id: string;
  created_at: string;
  filename: string;
  mode: string;
  model: string;
  findings: Finding[];
  case: {
    positive: CaseFinding[];
    uncertain: CaseFinding[];
    negative_focus: CaseFinding[];
    limitations: string[];
  };
  heatmaps: string[];
  timing: { predict_s: number; gradcam_s: number; input_check?: string[] };
  report_status: "pending" | "ready" | "failed";
  report: {
    source: string;
    attempts: number;
    violations_first: { type: string; detail: string }[];
    llm_model: string;
    latency_s: number;
    error?: string | null;
  } | null;
  report_md: string | null;
  reviews: Review[];
  questions: { id: number; question: string; answer: Answer }[];
}

export interface CaseSummary {
  id: string;
  created_at: string;
  filename: string;
  mode: string;
  model: string;
  report_status: string;
  decision: string | null;
  positive: string[];
  uncertain: string[];
}

export interface LabelMetrics {
  label: string;
  n_pos: number | null;
  auroc: number | null;
  auroc_ci_low: number | null;
  auroc_ci_high: number | null;
  auprc: number | null;
  sens_positive: number | null;
  spec_positive: number | null;
  ppv_positive: number | null;
  sens_not_negative: number | null;
  npv_negative: number | null;
  pct_positive: number | null;
  pct_uncertain: number | null;
  ece_calibrated: number | null;
  low_support: boolean;
  t_low: number | null;
  t_high: number | null;
}

export interface ModeInfo {
  name: string;
  members: string[];
  test_auroc: number | null;
  val_auroc: number | null;
  run_id: string | null;
  registry: { name: string; version: string; alias: string; uri: string } | null;
  per_label: LabelMetrics[];
}

export interface FlagRate {
  label: string;
  observed_positive: number;
  observed_uncertain: number;
  expected_positive: number | null;
  expected_uncertain: number | null;
  ratio_positive: number | null;
}

export interface Monitoring {
  cases: number;
  by_mode: Record<string, number>;
  per_day: { day: string; cases: number; reviews: number }[];
  latency: Record<"predict_p50" | "predict_p95" | "gradcam_p50" | "report_p50" | "report_p95", number | null>;
  findings_per_image: { mean: number | null; histogram: Record<string, number> };
  flag_rates: FlagRate[];
  drift: { mean_positive_ratio: number | null; labels_over_2x: string[]; min_cases: number; enough_cases: boolean };
  reports: { ready: number; sources: Record<string, number>; violations_first: Record<string, number> };
  reviews: { total: number; decisions: Record<string, number>; approval_rate: number | null; edit_ratio_mean: number | null; edit_ratios: number[] };
  rag: { questions: number; refusal_rate: number | null; latency_p50: number | null };
  mlflow: { enabled: boolean; run_id: string | null; experiment: string; tracking: string; error: string | null; events: number };
}

export interface ModelInfo {
  modes: Record<string, ModeInfo>;
  band: { sensitivity: number; specificity: number };
  default_mode: string | null;
  disclaimer: string;
  llm: { provider: string; model: string; available: boolean; error: string | null };
  knowledge_base: { available: boolean; error: string | null; covered_labels: string[]; n_docs?: number; n_chunks?: number };
  focus_labels: string[];
}

export interface Stats {
  cases: number;
  reviewed: number;
  decisions: { approved: number; edited: number; rejected: number };
  approval_rate: number | null;
  mean_edit_ratio: number | null;
  questions: number;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  models: () => request<ModelInfo>("/api/models"),
  stats: () => request<Stats>("/api/stats"),
  monitoring: () => request<Monitoring>("/api/monitoring"),
  cases: () => request<CaseSummary[]>("/api/cases"),
  getCase: (id: string) => request<CaseRecord>(`/api/cases/${id}`),
  upload: (file: File, mode: string) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("mode", mode);
    return request<CaseRecord>("/api/cases", { method: "POST", body: fd });
  },
  regenerate: (id: string) => request<{ report_status: string }>(`/api/cases/${id}/report`, { method: "POST" }),
  ask: (id: string, question: string) => request<Answer>(`/api/cases/${id}/ask`, json({ question })),
  review: (id: string, body: { decision: string; final_report?: string; comment?: string; reviewer?: string }) =>
    request<CaseRecord>(`/api/cases/${id}/review`, json(body)),
  imageUrl: (id: string) => `/api/cases/${id}/image`,
  heatmapUrl: (id: string, label: string) => `/api/cases/${id}/heatmaps/${encodeURIComponent(label)}`,
};

export const pct = (p: number) => (p < 0.01 ? `${(p * 100).toFixed(1)}%` : `${Math.round(p * 100)}%`);
export const label = (l: string) => l.replace(/_/g, " ");
export const fmt = (v: number | null | undefined, d = 3) => (v == null || Number.isNaN(v) ? "n/a" : v.toFixed(d));
export const share = (v: number | null | undefined) =>
  v == null ? "n/a" : v > 0 && v < 0.1 ? `${(v * 100).toFixed(1)}%` : `${Math.round(v * 100)}%`;
export const modeName = (m: string) => (m === "ensemble" ? "Ensemble" : m === "fast" ? "Fast" : m);

const cap = (t: string) => t.charAt(0).toUpperCase() + t.slice(1);
export const termOf = (c: CaseRecord, label: string) =>
  cap([...c.case.positive, ...c.case.uncertain, ...c.case.negative_focus].find((f) => f.label === label)?.term ??
    label.replace(/_/g, " ").toLowerCase());
export const when = (iso: string) =>
  new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
