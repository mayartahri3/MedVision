import { PointerEvent, useEffect, useRef, useState, WheelEvent } from "react";
import { Eye, EyeOff, Maximize, Minus, Plus, SlidersHorizontal, TriangleAlert } from "lucide-react";
import { api, CaseRecord } from "../api";
import { Group, pctText, STATUS_COLOR } from "../clinical";

interface Props { c: CaseRecord; group: Group | null; firstShow: boolean }

export default function ImageStage({ c, group, firstShow }: Props) {
  const [showMap, setShowMap] = useState(true);
  const [adjust, setAdjust] = useState(false);
  const [bright, setBright] = useState(1);
  const [contrast, setContrast] = useState(1);
  const [opacity, setOpacity] = useState(0.65);
  const [invert, setInvert] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [warnOpen, setWarnOpen] = useState(false);
  const drag = useRef<{ x: number; y: number; px: number; py: number } | null>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => { setZoom(1); setPan({ x: 0, y: 0 }); setWarnOpen(false); }, [c.id]);
  const z = (k: number) => setZoom((v) => Math.min(6, Math.max(1, +(v * k).toFixed(2))));
  const reset = () => { setZoom(1); setPan({ x: 0, y: 0 }); setBright(1); setContrast(1); setInvert(false); };

  const onDown = (e: PointerEvent) => {
    if (zoom === 1 || (e.target as Element).closest("button, input, .mv-pop")) return;
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
    setDragging(true);
  };
  const onMove = (e: PointerEvent) => {
    if (drag.current) setPan({ x: drag.current.px + e.clientX - drag.current.x, y: drag.current.py + e.clientY - drag.current.y });
  };
  const onUp = () => { drag.current = null; setDragging(false); };
  const onWheel = (e: WheelEvent) => { if (!(e.target as Element).closest(".mv-pop")) z(e.deltaY < 0 ? 1.15 : 1 / 1.15); };

  const warnings = c.timing.input_check ?? [];
  const color = group ? STATUS_COLOR[group.status] : "#7fe6ff";
  const peak = group?.peak;
  const showPin = showMap && !!peak && !!group?.mapLabel;
  const left = peak && peak[0] > 0.55;            // callout goes on the side away from the image edge

  return (
    <div className={`mv-stage${zoom > 1 ? " zoomed" : ""}${dragging ? " dragging" : ""}${c.timing.input_check?.length ? " warned" : ""}`} onPointerDown={onDown} onPointerMove={onMove}
      onPointerUp={onUp} onPointerCancel={onUp} onWheel={onWheel} onDoubleClick={reset}>
      <div className="mv-square" style={{ transform: `translate(-50%, -50%) translate(${pan.x}px, ${pan.y}px) scale(${zoom})` }}>
        <img src={api.imageUrl(c.id)} alt={`Chest X-ray ${c.filename}`} draggable={false}
          style={{ filter: `brightness(${bright}) contrast(${contrast})${invert ? " invert(1)" : ""}` }} />
        {showMap && group?.mapLabel && (
          <img key={group.mapLabel} className="mv-heat" src={api.heatmapUrl(c.id, group.mapLabel)} draggable={false}
            alt={`Where the AI looked for ${group.name.toLowerCase()}`} style={{ ["--op" as string]: opacity, opacity }} />
        )}
        <div key={`sweep-${c.id}`} className="mv-sweep" aria-hidden="true" />
        {showPin && <span className="mv-pin" style={{ left: `${peak![0] * 100}%`, top: `${peak![1] * 100}%`, ["--c" as string]: color }} />}
        {showPin && zoom === 1 && (
          <div key={`${c.id}-${group!.id}`} className={`mv-callout${firstShow ? " late" : ""}`} role="status"
            style={{ ["--c" as string]: color,
              left: left ? undefined : `calc(${peak![0] * 100}% + 22px)`, right: left ? `calc(${(1 - peak![0]) * 100}% + 22px)` : undefined,
              top: peak![1] > 0.55 ? `max(0px, calc(${peak![1] * 100}% - 190px))` : `max(0px, calc(${peak![1] * 100}% - 30px))` }}>
            <div className="top"><b>{group!.name}</b><span className="lvl">{group!.word}, {pctText(group!.driver.probability)}</span></div>
            <p>{group!.region ? `The AI looked mostly at the ${group!.region}.` : "Highlighted where the AI looked."} {group!.note}</p>
          </div>
        )}
        <span className="mv-lr" style={{ left: 6 }}>R</span>
        <span className="mv-lr" style={{ right: 6 }}>L</span>
      </div>

      {warnings.length > 0 && (
        <div className="mv-warn" role="note">
          <TriangleAlert aria-hidden />
          <div>
            This image differs from the X-rays the AI learned from, so its suggestions may be less reliable.{" "}
            <button onClick={() => setWarnOpen(!warnOpen)}>{warnOpen ? "Hide reasons" : "Why?"}</button>
            {warnOpen && <ul style={{ margin: "6px 0 0", paddingLeft: 18 }}>{warnings.map((w) => <li key={w}>{w}</li>)}</ul>}
          </div>
        </div>
      )}

      {adjust && (
        <div className="mv-pop" role="dialog" aria-label="Image adjustments">
          <label>Brightness<input type="range" min={0.5} max={1.8} step={0.05} value={bright} onChange={(e) => setBright(+e.target.value)} /></label>
          <label>Contrast<input type="range" min={0.5} max={2.5} step={0.05} value={contrast} onChange={(e) => setContrast(+e.target.value)} /></label>
          <label>AI focus<input type="range" min={0.15} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)} /></label>
          <small>Scroll to zoom, drag to move, double-click to reset. The highlight shows where the AI looked, not the extent of disease.</small>
        </div>
      )}

      <div className="mv-dock" role="toolbar" aria-label="Viewer tools">
        <button aria-pressed={showMap} onClick={() => setShowMap(!showMap)} disabled={!c.heatmaps.length}>
          {showMap ? <Eye aria-hidden /> : <EyeOff aria-hidden />}AI focus {showMap ? "on" : "off"}
        </button>
        <button aria-pressed={adjust} onClick={() => setAdjust(!adjust)}><SlidersHorizontal aria-hidden />Adjust</button>
        <button aria-pressed={invert} onClick={() => setInvert(!invert)}>Invert</button>
        <button onClick={() => z(1 / 1.25)} disabled={zoom <= 1} aria-label="Zoom out"><Minus aria-hidden /></button>
        <span className="zoom">{Math.round(zoom * 100)}%</span>
        <button onClick={() => z(1.25)} disabled={zoom >= 6} aria-label="Zoom in"><Plus aria-hidden /></button>
        <button onClick={reset} aria-label="Reset view" title="Reset view (or double-click the image)"><Maximize aria-hidden /></button>
      </div>
    </div>
  );
}
