import { PointerEvent, useEffect, useRef, useState, WheelEvent } from "react";
import { Contrast, Maximize, Minus, Plus, SunMedium } from "lucide-react";
import { api, CaseRecord, pct, termOf } from "../api";
import { useInfo } from "../App";

interface Props { c: CaseRecord; selected: string | null; onSelect: (label: string | null) => void }

export default function Viewer({ c, selected, onSelect }: Props) {
  const info = useInfo();
  const [opacity, setOpacity] = useState(0.6);
  const [show, setShow] = useState(true);
  const [bright, setBright] = useState(1);
  const [contrast, setContrast] = useState(1);
  const [invert, setInvert] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number; px: number; py: number } | null>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => { setZoom(1); setPan({ x: 0, y: 0 }); }, [c.id]);
  const reset = () => { setZoom(1); setPan({ x: 0, y: 0 }); setBright(1); setContrast(1); setInvert(false); };
  const z = (k: number) => setZoom((v) => Math.min(6, Math.max(1, +(v * k).toFixed(2))));

  const f = c.findings.find((x) => x.label === selected);
  const region = [...c.case.positive, ...c.case.uncertain].find((x) => x.label === selected)?.attention_region;
  const reg = info?.modes[c.mode]?.registry;

  const onDown = (e: PointerEvent) => {
    if (zoom === 1) return;
    (e.target as Element).setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
    setDragging(true);
  };
  const onMove = (e: PointerEvent) => {
    if (!drag.current) return;
    setPan({ x: drag.current.px + (e.clientX - drag.current.x), y: drag.current.py + (e.clientY - drag.current.y) });
  };
  const onUp = () => { drag.current = null; setDragging(false); };
  const onWheel = (e: WheelEvent) => { z(e.deltaY < 0 ? 1.15 : 1 / 1.15); };

  return (
    <>
      <div className="vtools" role="toolbar" aria-label="Viewer tools">
        <div className="group">
          <label htmlFor="map">Map</label>
          <select id="map" value={selected ?? ""} onChange={(e) => onSelect(e.target.value || null)} disabled={!c.heatmaps.length}>
            {!c.heatmaps.length && <option value="">no finding to show</option>}
            {c.heatmaps.map((l) => <option key={l} value={l}>{termOf(c, l)}</option>)}
          </select>
          <button className="btn dark" aria-pressed={show} onClick={() => setShow(!show)} disabled={!c.heatmaps.length}>
            {show ? "Hide map" : "Show map"}
          </button>
        </div>
        <label>Opacity
          <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)} aria-label="Map opacity" />
        </label>
        <label title="Brightness"><SunMedium size={16} aria-hidden /><span className="sr">Brightness</span>
          <input type="range" min={0.5} max={1.8} step={0.05} value={bright} onChange={(e) => setBright(+e.target.value)} aria-label="Brightness" />
        </label>
        <label title="Contrast"><Contrast size={16} aria-hidden /><span className="sr">Contrast</span>
          <input type="range" min={0.5} max={2.5} step={0.05} value={contrast} onChange={(e) => setContrast(+e.target.value)} aria-label="Contrast" />
        </label>
        <span className="spacer" />
        <div className="group">
          <button className="btn dark" aria-pressed={invert} onClick={() => setInvert(!invert)} title="Invert grey levels">Invert</button>
          <button className="btn dark" onClick={() => z(1 / 1.25)} aria-label="Zoom out" disabled={zoom <= 1}><Minus aria-hidden /></button>
          <span style={{ minWidth: 38, textAlign: "center" }}>{Math.round(zoom * 100)}%</span>
          <button className="btn dark" onClick={() => z(1.25)} aria-label="Zoom in" disabled={zoom >= 6}><Plus aria-hidden /></button>
          <button className="btn dark" onClick={reset} aria-label="Reset view" title="Reset view"><Maximize aria-hidden /></button>
        </div>
      </div>

      <div className={`stage${dragging ? " dragging" : ""}`} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp}
        onPointerCancel={onUp} onWheel={onWheel} onDoubleClick={reset} style={{ cursor: zoom > 1 ? undefined : "default" }}>
        <div className="layers" style={{ transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}>
          <img src={api.imageUrl(c.id)} alt={`Chest X-ray ${c.filename}`} draggable={false}
            style={{ filter: `brightness(${bright}) contrast(${contrast})${invert ? " invert(1)" : ""}` }} />
          {show && selected && (
            <img src={api.heatmapUrl(c.id, selected)} alt={`Model attention for ${termOf(c, selected)}`} draggable={false} style={{ opacity }} />
          )}
        </div>
        <div className="overlay-text tl"><b>{c.filename}</b><br />{new Date(c.created_at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" })}</div>
        <div className="overlay-text tr">{reg ? `${reg.name} v${reg.version}` : c.model}<br />R is image left</div>
        {selected && f && show && (
          <div className="overlay-text bl">
            <b>{termOf(c, selected)}</b> {pct(f.probability)}{region && <><br />strongest over the {region}</>}
          </div>
        )}
        {selected && show && <div className="overlay-text br">attention low<span className="colorbar" aria-hidden />high</div>}
      </div>
      <div className="vfoot">
        Read in {c.timing.predict_s.toFixed(1)} s, maps in {c.timing.gradcam_s.toFixed(1)} s. Scroll to zoom, drag to pan, double-click to reset.
        Maps show where the network looked, not the extent of disease.
      </div>
    </>
  );
}
