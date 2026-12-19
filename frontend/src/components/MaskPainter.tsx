import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { Eraser, Paintbrush, RotateCcw, SquareDashed } from "lucide-react";
import { Button, cx, Slider } from "./ui";

export interface MaskHandle {
  /** White-on-black PNG data URL at the image's native size, or null when empty. */
  exportMask: () => string | null;
}

/** Paint the area to regenerate over an image. */
export const MaskPainter = forwardRef<MaskHandle, { src: string; width: number; height: number }>(function MaskPainter({ src, width, height }, ref) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [brush, setBrush] = useState(Math.round(Math.max(width, height) / 18));
  const [erase, setErase] = useState(false);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  const drawing = useRef(false);
  const last = useRef<{ x: number; y: number } | null>(null);

  useEffect(() => {
    const c = canvas.current!;
    c.width = width;
    c.height = height;
    c.getContext("2d")!.clearRect(0, 0, width, height);
  }, [src, width, height]);

  useImperativeHandle(ref, () => ({
    exportMask() {
      const c = canvas.current!;
      const data = c.getContext("2d")!.getImageData(0, 0, width, height).data;
      let any = false;
      for (let i = 3; i < data.length; i += 4 * 97) if (data[i] > 0) { any = true; break; }
      if (!any) {
        for (let i = 3; i < data.length; i += 4) if (data[i] > 0) { any = true; break; }
      }
      if (!any) return null;
      const out = document.createElement("canvas");
      out.width = width;
      out.height = height;
      const ctx = out.getContext("2d")!;
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, width, height);
      // turn every painted pixel white
      ctx.globalCompositeOperation = "source-over";
      const tmp = document.createElement("canvas");
      tmp.width = width;
      tmp.height = height;
      const t = tmp.getContext("2d")!;
      t.drawImage(c, 0, 0);
      t.globalCompositeOperation = "source-in";
      t.fillStyle = "#fff";
      t.fillRect(0, 0, width, height);
      ctx.drawImage(tmp, 0, 0);
      return out.toDataURL("image/png");
    },
  }));

  const pos = (e: React.PointerEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    return { x: ((e.clientX - r.left) / r.width) * width, y: ((e.clientY - r.top) / r.height) * height, sx: e.clientX - r.left, sy: e.clientY - r.top, scale: r.width / width };
  };

  const stroke = (from: { x: number; y: number }, to: { x: number; y: number }) => {
    const ctx = canvas.current!.getContext("2d")!;
    ctx.globalCompositeOperation = erase ? "destination-out" : "source-over";
    ctx.strokeStyle = "rgba(242,165,65,1)";
    ctx.lineWidth = brush;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
  };

  const fillAll = (clear: boolean) => {
    const ctx = canvas.current!.getContext("2d")!;
    ctx.globalCompositeOperation = "source-over";
    ctx.clearRect(0, 0, width, height);
    if (!clear) {
      ctx.fillStyle = "rgba(242,165,65,1)";
      ctx.fillRect(0, 0, width, height);
    }
  };

  const [scale, setScale] = useState(1);
  return (
    <div className="flex w-full flex-col items-center gap-3">
      <div className="flex flex-wrap items-center gap-2 self-stretch rounded-md border border-line bg-panel px-3 py-2">
        <Button variant={erase ? "quiet" : "ghost"} className={cx(!erase && "text-safelight")} onClick={() => setErase(false)} aria-pressed={!erase}>
          <Paintbrush className="h-4 w-4" /> Paint
        </Button>
        <Button variant={erase ? "ghost" : "quiet"} className={cx(erase && "text-safelight")} onClick={() => setErase(true)} aria-pressed={erase}>
          <Eraser className="h-4 w-4" /> Erase
        </Button>
        <div className="w-48 px-2">
          <Slider label="Brush" value={brush} min={4} max={Math.round(Math.max(width, height) / 4)} onChange={setBrush} format={(v) => `${v}px`} />
        </div>
        <span className="flex-1" />
        <Button variant="quiet" onClick={() => fillAll(false)} title="Mask everything">
          <SquareDashed className="h-4 w-4" /> All
        </Button>
        <Button variant="quiet" onClick={() => fillAll(true)}>
          <RotateCcw className="h-4 w-4" /> Clear
        </Button>
      </div>
      <div className="relative inline-block max-w-full">
        <img src={src} alt="Image being edited" className="block max-h-[calc(100vh-320px)] max-w-full select-none" draggable={false} />
        <canvas
          ref={canvas}
          className="absolute inset-0 h-full w-full cursor-none touch-none opacity-55"
          onPointerDown={(e) => {
            drawing.current = true;
            (e.target as HTMLElement).setPointerCapture(e.pointerId);
            const p = pos(e);
            last.current = p;
            stroke(p, p);
          }}
          onPointerMove={(e) => {
            const p = pos(e);
            setCursor({ x: p.sx, y: p.sy });
            setScale(p.scale);
            if (drawing.current && last.current) {
              stroke(last.current, p);
              last.current = p;
            }
          }}
          onPointerUp={() => {
            drawing.current = false;
            last.current = null;
          }}
          onPointerLeave={() => setCursor(null)}
        />
        {cursor && (
          <div
            className="pointer-events-none absolute rounded-full border border-paper mix-blend-difference"
            style={{ left: cursor.x - (brush * scale) / 2, top: cursor.y - (brush * scale) / 2, width: brush * scale, height: brush * scale }}
          />
        )}
      </div>
      <p className="text-xs text-faint">Paint over the area to regenerate. Everything else is kept exactly as it is.</p>
    </div>
  );
});
