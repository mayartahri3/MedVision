import { useRef, useState } from "react";
import { Upload } from "lucide-react";
import { modeName } from "../api";
import { useInfo } from "../App";

interface Props { busy: boolean; error: string | null; mode: string; setMode: (m: string) => void; onFile: (f: File) => void }

export default function DropZone({ busy, error, mode, setMode, onFile }: Props) {
  const info = useInfo();
  const [over, setOver] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const modes = info ? Object.keys(info.modes) : [];
  const m = info?.modes[mode];

  return (
    <div style={{ display: "grid", gridRow: "1 / -1" }}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f && !busy) onFile(f); }}>
      <div className={`drop${over ? " over" : ""}`}>
        <Upload className="icon" aria-hidden />
        <h2>{busy ? "Reading the image" : "Drop a chest X-ray here"}</h2>
        <p>{busy ? "Findings and attention maps take a few seconds." : "Frontal view (PA or AP). PNG, JPG or DICOM, up to 25 MB."}</p>
        {busy ? <div className="progress" role="progressbar" aria-label="Reading"><i /></div> : (
          <>
            <input ref={input} type="file" accept=".png,.jpg,.jpeg,.dcm,.dicom" hidden
              onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
            <button className="btn primary" disabled={!modes.length} onClick={() => input.current?.click()}>Choose an image</button>
          </>
        )}
        {modes.length > 1 && !busy && (
          <div className="modes">
            <div className="seg" role="group" aria-label="Model">
              {modes.map((x) => <button key={x} aria-pressed={mode === x} onClick={() => setMode(x)}>{modeName(x)}</button>)}
            </div>
            {m && (
              <small>
                {m.members.length > 1 ? `${m.members.length} networks averaged, most accurate` : "One network, several times faster"}
                {m.test_auroc != null && `, test AUROC ${m.test_auroc.toFixed(3)}`}
              </small>
            )}
          </div>
        )}
        {!modes.length && info && <p style={{ marginTop: "1rem" }}>No model is installed. Run <code>python scripts/fetch_serving_models.py</code>.</p>}
        {error && <p className="error">{error}</p>}
      </div>
    </div>
  );
}
