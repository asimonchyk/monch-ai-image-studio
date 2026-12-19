import type { ReactNode } from "react";
import { Download, Square, Star } from "lucide-react";
import { api, downloadUrl, formatDuration, thumbUrl, type ImageRec, type Job } from "../lib/api";
import { Button, cx } from "./ui";

/** The light table: big image area with the safelight progress bar on top. */
export function Canvas({ job, onCancel, children, empty }: { job: Job | null; onCancel?: () => void; children?: ReactNode; empty?: ReactNode }) {
  const active = job && (job.status === "queued" || job.status === "running");
  return (
    <div className="relative flex min-h-[420px] flex-1 flex-col overflow-hidden rounded-lg border border-line">
      <div className="h-1 w-full bg-ink">
        {job && (
          <div
            className={cx("safelight-bar h-full", job.status === "queued" && "safelight-pulse")}
            style={{ width: `${job.status === "queued" ? 100 : Math.max(2, job.progress * 100)}%`, opacity: active ? 1 : job.status === "completed" ? 0 : 0.4 }}
          />
        )}
      </div>
      <div className="lighttable relative flex flex-1 items-center justify-center overflow-auto p-4">
        {active && job.preview && !children && (
          <img src={job.preview} alt="Preview of the image being generated" className="max-h-full max-w-full rounded opacity-90 [image-rendering:auto]" style={{ minWidth: 256 }} />
        )}
        {children ?? (!active && empty)}
      </div>
      {active && (
        <div className="flex items-center gap-4 border-t border-line bg-panel px-4 py-2.5 text-sm" aria-live="polite">
          <span className="text-safelight">{job.status === "queued" ? `Queued${job.queue_position ? ` (#${job.queue_position})` : ""}` : `${Math.round(job.progress * 100)}%`}</span>
          <span className="min-w-0 flex-1 truncate text-muted">{job.message}</span>
          {job.eta_seconds != null && <span className="text-muted">about {formatDuration(job.eta_seconds)} left</span>}
          {onCancel && (
            <Button variant="quiet" onClick={onCancel} className="py-1">
              <Square className="h-3.5 w-3.5" /> Cancel
            </Button>
          )}
        </div>
      )}
      {job?.status === "failed" && (
        <div className="border-t border-bad/40 bg-bad/10 px-4 py-2.5 text-sm text-paper" role="alert">
          <span className="font-semibold text-bad">Failed. </span>
          {job.error}
        </div>
      )}
      {job?.status === "cancelled" && <div className="border-t border-line bg-panel px-4 py-2.5 text-sm text-muted">Cancelled.</div>}
      {job?.result?.warnings?.length ? (
        <div className="border-t border-warn/30 bg-warn/5 px-4 py-2 text-xs text-warn">{job.result.warnings.join(" · ")}</div>
      ) : null}
    </div>
  );
}

/** Horizontal strip of result thumbnails. */
export function FilmStrip({ images, selected, onSelect }: { images: ImageRec[]; selected?: string | null; onSelect: (img: ImageRec) => void }) {
  if (!images.length) return null;
  return (
    <div className="scroll-thin flex gap-2 overflow-x-auto rounded-lg border border-line bg-panel p-2">
      {images.map((img) => (
        <button
          key={img.id}
          onClick={() => onSelect(img)}
          className={cx("shrink-0 overflow-hidden rounded border-2", selected === img.id ? "border-safelight" : "border-transparent hover:border-line")}
          title={img.seed != null ? `Seed ${img.seed}` : undefined}
        >
          <img src={thumbUrl(img.id)} alt="" className="h-20 w-20 object-cover" loading="lazy" />
        </button>
      ))}
    </div>
  );
}

export function ImageActions({ img, onFavorite, extra }: { img: ImageRec; onFavorite?: (v: boolean) => void; extra?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-2 text-sm">
      <span className="text-muted">
        {img.width} × {img.height}
        {img.seed != null && <> · seed {img.seed}</>}
      </span>
      <span className="flex-1" />
      {extra}
      {onFavorite && (
        <Button
          variant="quiet"
          aria-pressed={img.favorite}
          onClick={async () => {
            await api.patch(`/history/${img.id}`, { favorite: !img.favorite });
            onFavorite(!img.favorite);
          }}
        >
          <Star className={cx("h-4 w-4", img.favorite && "fill-safelight text-safelight")} /> {img.favorite ? "Favorited" : "Favorite"}
        </Button>
      )}
      <a href={downloadUrl(img.id)} className="inline-flex items-center gap-2 rounded-md border border-line px-3.5 py-2 hover:bg-raised">
        <Download className="h-4 w-4" /> Download PNG
      </a>
    </div>
  );
}
