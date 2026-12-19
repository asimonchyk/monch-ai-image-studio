import { useCallback, useEffect, useRef, useState } from "react";
import { ImagePlus, Library, Loader2, X } from "lucide-react";
import { api, thumbUrl, type ImageRec } from "../lib/api";
import { Button, cx } from "./ui";

/** Drag-and-drop / file picker / library picker for a source image. */
export function ImageSource({
  value,
  onChange,
  label = "Source image",
}: {
  value: ImageRec | null;
  onChange: (img: ImageRec | null) => void;
  label?: string;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const [picking, setPicking] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  const upload = useCallback(
    async (file: File) => {
      setError(null);
      setBusy(true);
      try {
        onChange(await api.upload(file));
      } catch (e) {
        setError((e as Error).message);
      } finally {
        setBusy(false);
      }
    },
    [onChange],
  );

  // paste from clipboard
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const f = Array.from(e.clipboardData?.files ?? []).find((f) => f.type.startsWith("image/"));
      if (f) upload(f);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [upload]);

  return (
    <div>
      <div className="mb-1.5 text-[13px] text-muted">{label}</div>
      {value ? (
        <div className="flex items-center gap-3 rounded-md border border-line bg-raised p-2">
          <img src={thumbUrl(value.id)} alt="" className="h-14 w-14 rounded object-cover" />
          <div className="min-w-0 flex-1 text-sm">
            <div className="truncate">{value.original_name || value.prompt || `${value.kind} image`}</div>
            <div className="text-xs text-muted">
              {value.width} × {value.height}
            </div>
          </div>
          <Button variant="quiet" className="px-2" aria-label="Remove source image" onClick={() => onChange(null)}>
            <X className="h-4 w-4" />
          </Button>
        </div>
      ) : (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            const f = e.dataTransfer.files[0];
            if (f) upload(f);
          }}
          className={cx(
            "flex flex-col items-center gap-2 rounded-md border border-dashed px-4 py-6 text-center transition-colors",
            drag ? "border-safelight bg-safelight/5" : "border-line",
          )}
        >
          {busy ? <Loader2 className="h-6 w-6 animate-spin text-safelight" /> : <ImagePlus className="h-6 w-6 text-muted" />}
          <p className="text-sm text-muted">Drop an image here, paste it, or</p>
          <div className="flex gap-2">
            <Button onClick={() => input.current?.click()} disabled={busy}>
              Choose file
            </Button>
            <Button onClick={() => setPicking(true)} disabled={busy}>
              <Library className="h-4 w-4" /> From library
            </Button>
          </div>
          <p className="text-xs text-faint">PNG, JPEG, WebP, BMP or TIFF</p>
          <input
            ref={input}
            type="file"
            accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) upload(f);
              e.target.value = "";
            }}
          />
        </div>
      )}
      {error && <p className="mt-2 text-sm text-bad">{error}</p>}
      {picking && <LibraryPicker onClose={() => setPicking(false)} onPick={(img) => (onChange(img), setPicking(false))} />}
    </div>
  );
}

function LibraryPicker({ onClose, onPick }: { onClose: () => void; onPick: (img: ImageRec) => void }) {
  const [items, setItems] = useState<ImageRec[] | null>(null);
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    ref.current?.showModal();
    api.get<{ items: ImageRec[] }>("/history?limit=120").then((r) => setItems(r.items));
  }, []);
  return (
    <dialog
      ref={ref}
      onClose={onClose}
      className="m-auto w-[min(900px,92vw)] rounded-lg border border-line bg-panel p-0 text-paper backdrop:bg-black/70"
    >
      <div className="flex items-center justify-between border-b border-line px-5 py-3">
        <h2 className="font-semibold">Choose from library</h2>
        <Button variant="quiet" aria-label="Close" onClick={() => ref.current?.close()}>
          <X className="h-4 w-4" />
        </Button>
      </div>
      <div className="scroll-thin grid max-h-[65vh] grid-cols-3 gap-2 overflow-y-auto p-4 sm:grid-cols-5">
        {items === null && <p className="col-span-full text-sm text-muted">Loading…</p>}
        {items?.length === 0 && <p className="col-span-full text-sm text-muted">The library is empty. Generate or upload an image first.</p>}
        {items?.map((img) => (
          <button
            key={img.id}
            onClick={() => onPick(img)}
            className="group overflow-hidden rounded border border-line hover:border-safelight"
            title={img.prompt ?? img.original_name ?? ""}
          >
            <img src={thumbUrl(img.id)} alt="" loading="lazy" className="aspect-square w-full object-cover" />
            <span className="block truncate px-1.5 py-1 text-left text-[11px] text-muted">
              {img.width}×{img.height}
            </span>
          </button>
        ))}
      </div>
    </dialog>
  );
}
