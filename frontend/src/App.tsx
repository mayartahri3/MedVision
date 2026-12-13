import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { Navigate, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { ListChecks, Plus } from "lucide-react";
import { api, CaseSummary, ModelInfo } from "./api";
import ReadingPage from "./pages/ReadingPage";
import WorklistPage from "./pages/WorklistPage";
import AdminPage from "./pages/AdminPage";

interface Ctx { info: ModelInfo | null; cases: CaseSummary[] | null; refresh: () => void }
const AppContext = createContext<Ctx>({ info: null, cases: null, refresh: () => {} });
export const useApp = () => useContext(AppContext);
export const useInfo = () => useContext(AppContext).info;     // used by the admin pages

const when = (iso: string) => new Date(iso).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });

function caseState(c: CaseSummary): { dot: string; text: string; cls: string } {
  const dot = c.positive.length ? "var(--mv-likely)" : c.uncertain.length ? "var(--mv-possible)" : "var(--mv-clear)";
  if (c.decision === "approved" || c.decision === "edited") return { dot, text: "signed", cls: "signed" };
  if (c.decision === "rejected") return { dot, text: "discarded", cls: "" };
  return { dot, text: "to read", cls: "" };
}

function Rail({ cases }: { cases: CaseSummary[] | null }) {
  const { pathname } = useLocation();
  const current = pathname.startsWith("/cases/") ? pathname.split("/")[2] : null;
  const toRead = (cases ?? []).filter((c) => !c.decision).length;
  return (
    <aside className="mv-rail mv-glass" aria-label="Navigation and case queue">
      <NavLink to="/" className="mv-brand">MedVision</NavLink>
      <NavLink to="/" end className="mv-navbtn"><Plus aria-hidden />New read</NavLink>
      <NavLink to="/worklist" className="mv-navbtn"><ListChecks aria-hidden />Worklist</NavLink>
      <h2>Queue{toRead ? `, ${toRead} to read` : ""}</h2>
      <nav className="mv-queue" aria-label="Recent studies">
        {(cases ?? []).slice(0, 12).map((c) => {
          const s = caseState(c);
          return (
            <NavLink key={c.id} to={`/cases/${c.id}`} className={`mv-qitem${current === c.id ? " current" : ""}`}
              aria-label={`${c.filename}, received ${when(c.created_at)}, ${c.positive.length ? `${c.positive.length} likely findings` : "nothing likely"}, ${s.text}`}>
              <span className="mv-qthumb">
                <img src={api.imageUrl(c.id)} alt="" loading="lazy" />
                <span className="mv-qdot" style={{ background: s.dot }} />
              </span>
              <span>{when(c.created_at)}</span>
              <span className={`mv-qstate ${s.cls}`}>{s.text}</span>
            </NavLink>
          );
        })}
      </nav>
      <div className="mv-railfoot">
        Decision support only, not a medical device.
        <br /><NavLink to="/admin">Admin</NavLink>
      </div>
    </aside>
  );
}

export default function App() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [cases, setCases] = useState<CaseSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { pathname } = useLocation();
  const refresh = useCallback(() => { api.cases().then(setCases).catch(() => {}); }, []);

  useEffect(() => { api.models().then(setInfo).catch((e) => setError(e.message)); refresh(); }, [refresh]);

  if (pathname.startsWith("/admin"))
    return <AppContext.Provider value={{ info, cases, refresh }}><AdminPage /></AppContext.Provider>;

  return (
    <AppContext.Provider value={{ info, cases, refresh }}>
      <div className="mv">
        <Rail cases={cases} />
        {error ? (
          <div className="mv-page">
            <p className="mv-err">The analysis server is not reachable ({error}). Start it with <code>python -m uvicorn api.main:app --port 8000</code>, then reload.</p>
          </div>
        ) : (
          <Routes>
            <Route path="/" element={<ReadingPage />} />
            <Route path="/cases/:id" element={<ReadingPage />} />
            <Route path="/worklist" element={<WorklistPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        )}
      </div>
    </AppContext.Provider>
  );
}
