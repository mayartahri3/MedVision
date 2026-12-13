import { useState } from "react";
import { Link } from "react-router-dom";
import ModelsPage from "./ModelsPage";
import MonitoringPage from "./MonitoringPage";

// Technical view for the team and the project defense: model performance and serving monitoring.
// Kept out of the radiologist's interface on purpose.
export default function AdminPage() {
  const [tab, setTab] = useState<"models" | "monitoring">("models");
  return (
    <div className="mv-admin">
      <div className="mv-admin-bar">
        <b style={{ fontSize: 17 }}>MedVision admin</b>
        <div className="seg" role="group" aria-label="Section">
          <button aria-pressed={tab === "models"} onClick={() => setTab("models")}>Models</button>
          <button aria-pressed={tab === "monitoring"} onClick={() => setTab("monitoring")}>Monitoring</button>
        </div>
        <span style={{ flex: 1 }} />
        <Link to="/">Back to reading</Link>
      </div>
      {tab === "models" ? <ModelsPage /> : <MonitoringPage />}
    </div>
  );
}
