import { useCallback, useRef, useState } from "react";

/** Before/after comparison. The "after" image defines the frame; "before" is stretched to match. */
export function CompareSlider({ before, after, labels = ["Before", "After"] }: { before: string; after: string; labels?: [string, string] }) {
  const [pos, setPos] = useState(50);
  const box = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);

  const move = useCallback((clientX: number) => {
    const r = box.current?.getBoundingClientRect();
    if (!r) return;
    setPos(Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100)));
  }, []);

  return (
    <div
      ref={box}
      className="relative max-h-full max-w-full touch-none select-none overflow-hidden"
      onPointerDown={(e) => {
        dragging.current = true;
        (e.target as HTMLElement).setPointerCapture(e.pointerId);
        move(e.clientX);
      }}
      onPointerMove={(e) => dragging.current && move(e.clientX)}
      onPointerUp={() => (dragging.current = false)}
    >
      <img src={after} alt={labels[1]} className="block max-h-[calc(100vh-220px)] max-w-full object-contain" draggable={false} />
      <img
        src={before}
        alt={labels[0]}
        className="absolute inset-0 h-full w-full object-fill"
        style={{ clipPath: `inset(0 ${100 - pos}% 0 0)`, imageRendering: "auto" }}
        draggable={false}
      />
      <div className="pointer-events-none absolute inset-y-0" style={{ left: `${pos}%` }}>
        <div className="absolute inset-y-0 -ml-px w-0.5 bg-safelight shadow-[0_0_12px_var(--color-safelight)]" />
        <div className="absolute top-1/2 -ml-4 -mt-4 flex h-8 w-8 items-center justify-center rounded-full border-2 border-safelight bg-ink text-xs text-safelight">
          ⇆
        </div>
      </div>
      <span className="absolute left-3 top-3 rounded bg-ink/80 px-2 py-0.5 text-xs">{labels[0]}</span>
      <span className="absolute right-3 top-3 rounded bg-ink/80 px-2 py-0.5 text-xs">{labels[1]}</span>
      <input
        type="range"
        min={0}
        max={100}
        value={pos}
        onChange={(e) => setPos(Number(e.target.value))}
        className="sr-only"
        aria-label="Comparison position"
      />
    </div>
  );
}
