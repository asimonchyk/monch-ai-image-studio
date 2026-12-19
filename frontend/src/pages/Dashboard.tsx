import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Brush, Maximize2, Sparkles, Wand2 } from "lucide-react";
import { api, formatBytes, KIND_LABEL, thumbUrl, type ImageRec, type SystemInfo } from "../lib/api";
import { useGpu, useModels, usePoll } from "../lib/hooks";
import { Notice, PageHeader, cx } from "../components/ui";

export function Dashboard() {
  const { data: gpu } = useGpu(1500);
  const { data: info } = usePoll<SystemInfo>("/system/info", 0);
  const { data: models } = useModels();
  const { data: stats } = usePoll<{ total: number; bytes: number; by_kind: Record<string, number>; favorites: number }>("/stats", 0);
  const [recent, setRecent] = useState<ImageRec[]>([]);
  useEffect(() => {
    api.get<{ items: ImageRec[] }>("/history?limit=12").then((r) => setRecent(r.items));
  }, []);

  const hasDiffusion = models?.installed.some((m) => m.kind === "diffusion");
  const hasUpscaler = models?.installed.some((m) => m.kind === "upscaler");
  const memPct = gpu?.memory_used_pct ?? 0;

  return (
    <>
      <PageHeader title="Dashboard" subtitle="Everything here runs on this computer. No cloud services, no telemetry." />

      {models && (!hasDiffusion || !hasUpscaler) && (
        <div className="mb-6">
          <Notice level="info">
            {!hasDiffusion && !hasUpscaler ? "No models are installed yet. " : !hasDiffusion ? "No image generation model is installed. " : "No upscaling model is installed. "}
            <Link to="/models" className="text-safelight underline-offset-2 hover:underline">
              Open the Model Manager
            </Link>{" "}
            to install Stable Diffusion 1.5 and Real-ESRGAN. Nothing is downloaded without your approval.
          </Notice>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-[1.3fr_1fr]">
        {/* GPU monitor */}
        <section className="rounded-lg border border-line bg-panel p-5" aria-label="GPU monitor">
          <div className="flex items-baseline justify-between">
            <h2 className="text-lg font-semibold">{gpu?.available ? gpu.name : "No NVIDIA GPU"}</h2>
            <span className="text-sm text-muted">{gpu?.driver_version && `Driver ${gpu.driver_version}`}</span>
          </div>
          {gpu?.available ? (
            <>
              <div className="mt-5">
                <div className="mb-2 flex items-baseline justify-between text-sm">
                  <span className="text-muted">Video memory</span>
                  <span>
                    <span className="text-2xl font-semibold text-dev">{((gpu.memory_used_mb ?? 0) / 1024).toFixed(2)}</span>
                    <span className="text-muted"> / {((gpu.memory_total_mb ?? 0) / 1024).toFixed(1)} GB used</span>
                  </span>
                </div>
                <div className="h-3 overflow-hidden rounded-full bg-line">
                  <div className={cx("h-full rounded-full transition-all", memPct > 90 ? "bg-bad" : "bg-dev")} style={{ width: `${memPct}%` }} />
                </div>
                <div className="mt-1.5 text-xs text-faint">{((gpu.memory_free_mb ?? 0) / 1024).toFixed(2)} GB available</div>
              </div>
              <dl className="mt-6 grid grid-cols-3 gap-4 text-sm">
                <Stat label="GPU load" value={gpu.utilization_pct != null ? `${gpu.utilization_pct}%` : "–"} />
                <Stat label="Temperature" value={gpu.temperature_c != null ? `${gpu.temperature_c}°C` : "–"} warn={(gpu.temperature_c ?? 0) > 83} />
                <Stat label="Power" value={gpu.power_draw_w != null ? `${gpu.power_draw_w.toFixed(0)} W` : "–"} />
              </dl>
            </>
          ) : (
            <p className="mt-3 text-sm text-muted">Images are processed on the CPU. Generation takes minutes per image; upscaling works but is slow.</p>
          )}
          <div className="mt-6 border-t border-line pt-4 text-sm">
            <div className="text-muted">Current task</div>
            {gpu?.current_job ? (
              <div className="mt-1 flex items-center gap-3">
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-line">
                  <div className="safelight-bar h-full" style={{ width: `${gpu.current_job.progress * 100}%` }} />
                </div>
                <span className="w-[55%] truncate">
                  {gpu.current_job.type}: {gpu.current_job.message}
                </span>
              </div>
            ) : (
              <div className="mt-1">Idle{gpu?.queued ? `, ${gpu.queued} queued` : ""}</div>
            )}
            {gpu?.current_download && (
              <div className="mt-2 text-muted">
                Downloading: <span className="text-paper">{gpu.current_download.message}</span>
              </div>
            )}
            {gpu?.loaded.diffusion && (
              <div className="mt-2 text-xs text-faint">
                Loaded: {gpu.loaded.diffusion.model_id} ({gpu.loaded.diffusion.precision}, offload {gpu.loaded.diffusion.offload})
              </div>
            )}
          </div>
        </section>

        {/* hardware profile */}
        <section className="rounded-lg border border-line bg-panel p-5">
          <h2 className="text-lg font-semibold">Automatic settings</h2>
          <p className="mt-1 text-sm text-muted">Chosen from the detected hardware. Change them in Settings.</p>
          {info && (
            <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-3 text-sm">
              <Row k="Device" v={info.profile.device === "cuda" ? "GPU (CUDA)" : "CPU"} />
              <Row k="Precision" v={info.profile.precision.toUpperCase()} />
              <Row k="CPU offload" v={info.profile.offload === "none" ? "Off" : info.profile.offload} />
              <Row k="Attention slicing" v={info.profile.attention_slicing ? "On" : "Off"} />
              <Row k="Best SD 1.5 size" v={`up to ${info.profile.max_recommended_px}px`} />
              <Row k="Upscale tiles" v={`${info.profile.upscale_tile}px, auto`} />
            </dl>
          )}
          <ul className="mt-5 space-y-2 border-t border-line pt-4 text-sm">
            {info?.compatibility.checks.map((c) => (
              <li key={c.title} className="flex gap-2.5">
                <span className={cx("mt-1.5 h-2 w-2 shrink-0 rounded-full", c.level === "ok" ? "bg-ok" : c.level === "warn" ? "bg-warn" : "bg-bad")} />
                <span>
                  {c.title}
                  <span className="block text-xs text-faint">{c.detail}</span>
                </span>
              </li>
            ))}
          </ul>
        </section>
      </div>

      <div className="mt-6 grid grid-cols-2 gap-3 md:grid-cols-4">
        {[
          { to: "/generate", Icon: Sparkles, title: "Generate", text: "Text to image" },
          { to: "/upscale", Icon: Maximize2, title: "Upscale", text: "Up to 8K" },
          { to: "/enhance", Icon: Wand2, title: "Enhance", text: "Faces, detail, color" },
          { to: "/editor", Icon: Brush, title: "Edit", text: "Inpaint and outpaint" },
        ].map(({ to, Icon, title, text }) => (
          <Link key={to} to={to} className="group flex items-center gap-3 rounded-lg border border-line px-4 py-3.5 hover:border-safelight/50 hover:bg-panel">
            <Icon className="h-5 w-5 text-safelight" />
            <span>
              <span className="block font-medium">{title}</span>
              <span className="text-xs text-muted">{text}</span>
            </span>
          </Link>
        ))}
      </div>

      <section className="mt-8">
        <div className="mb-3 flex items-baseline justify-between">
          <h2 className="text-lg font-semibold">Recent images</h2>
          <span className="text-sm text-muted">
            {stats && `${stats.total} images, ${formatBytes(stats.bytes)} on disk`}{" "}
            <Link to="/history" className="ml-2 text-safelight hover:underline">
              Open library
            </Link>
          </span>
        </div>
        {recent.length ? (
          <div className="grid grid-cols-3 gap-2 sm:grid-cols-4 lg:grid-cols-6">
            {recent.map((img) => (
              <Link key={img.id} to={`/history?open=${img.id}`} className="group relative overflow-hidden rounded-md border border-line">
                <img src={thumbUrl(img.id)} alt={img.prompt ?? ""} className="aspect-square w-full object-cover" loading="lazy" />
                <span className="absolute bottom-1 left-1 rounded bg-ink/80 px-1.5 text-[11px] text-muted">{KIND_LABEL[img.kind] ?? img.kind}</span>
              </Link>
            ))}
          </div>
        ) : (
          <p className="text-sm text-muted">Nothing yet. Generated, upscaled and uploaded images will show up here.</p>
        )}
      </section>
    </>
  );
}

function Stat({ label, value, warn }: { label: string; value: string; warn?: boolean }) {
  return (
    <div>
      <dt className="text-muted">{label}</dt>
      <dd className={cx("mt-0.5 text-xl font-semibold tabular-nums", warn && "text-bad")}>{value}</dd>
    </div>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <>
      <dt className="text-muted">{k}</dt>
      <dd className="capitalize-first">{v}</dd>
    </>
  );
}
