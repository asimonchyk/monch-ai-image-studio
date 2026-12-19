// Typed client for the local backend. All requests go to the same origin (/api).

export type JobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export interface ImageRec {
  id: string;
  kind: string;
  width: number;
  height: number;
  file_size: number;
  parent_id: string | null;
  job_id: string | null;
  prompt: string | null;
  negative_prompt: string | null;
  model: string | null;
  seed: number | null;
  params: Record<string, unknown> | null;
  original_name: string | null;
  favorite: boolean;
  created_at: number;
}

export interface ImageDetail extends ImageRec {
  ancestors: ImageRec[];
  children: ImageRec[];
}

export interface Job {
  id: string;
  type: string;
  status: JobStatus;
  progress: number;
  message: string;
  stage: string | null;
  preview: string | null;
  result: { images?: ImageRec[]; warnings?: string[]; seed?: number; applied?: string[]; model?: InstalledModel } | null;
  error: string | null;
  params: Record<string, unknown>;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  eta_seconds: number | null;
  queue_position?: number;
}

export interface Compatibility {
  level: "compatible" | "limited" | "incompatible";
  note: string;
}

export interface InstalledModel {
  id: string;
  name: string;
  kind: "diffusion" | "upscaler" | "face";
  family: string;
  format: string;
  path: string;
  size_bytes: number;
  scale: number | null;
  source: string;
  installed_at: number;
  compatibility: Compatibility | null;
  vram_min_gb: number | null;
  vram_rec_gb: number | null;
  license: string | null;
  is_default: boolean;
}

export interface CatalogModel {
  id: string;
  name: string;
  kind: "diffusion" | "upscaler" | "face";
  family: string;
  description: string;
  size_bytes: number;
  vram_min_gb: number;
  vram_rec_gb: number;
  license: string;
  scale: number | null;
  tags: string[];
  homepage: string | null;
  installed: boolean;
  compatibility: Compatibility;
}

export interface ModelsResponse {
  installed: InstalledModel[];
  catalog: CatalogModel[];
  defaults: Record<string, string | null>;
  downloads: Record<string, string>;
  loaded: { diffusion: { model_id: string } | null; networks: string[] };
  vram_gb: number;
  inbox_dir: string;
}

export interface GpuInfo {
  available: boolean;
  name: string | null;
  driver_version: string | null;
  memory_total_mb: number | null;
  memory_used_mb: number | null;
  memory_free_mb: number | null;
  memory_used_pct: number | null;
  utilization_pct: number | null;
  temperature_c: number | null;
  power_draw_w: number | null;
  source: string;
  current_job: Job | null;
  current_download: Job | null;
  queued: number;
  loaded: { diffusion: { model_id: string; offload: string; precision: string } | null; networks: string[] };
  ram: { total_bytes: number | null; available_bytes: number | null };
}

export interface Profile {
  device: string;
  tier: string;
  vram_gb: number;
  precision: string;
  offload: string;
  attention_slicing: boolean;
  vae_tiling: boolean;
  max_recommended_px: number;
  upscale_tile: number;
}

export interface Preferences {
  device: "auto" | "cuda" | "cpu";
  precision: "auto" | "fp16" | "fp32";
  offload: "auto" | "none" | "model" | "sequential";
  attention_slicing: "auto" | "on" | "off";
  vae_tiling: boolean;
  tile_size: number;
  tile_overlap: number;
  cpu_fallback: boolean;
  default_diffusion_model: string | null;
  default_upscaler: string | null;
  default_face_model: string | null;
  keep_models_loaded: boolean;
  embed_metadata: boolean;
  thermal_limit_c: number;
}

export interface SystemInfo {
  version: string;
  profile: Profile;
  compatibility: { checks: { level: "ok" | "warn" | "error"; title: string; detail: string }[] };
  data_dir: string;
  bind: string;
  telemetry: boolean;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)["Content-Type"] = "application/json";
  }
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      if (typeof data.detail === "string") msg = data.detail;
      else if (Array.isArray(data.detail))
        msg = data.detail.map((d: { loc?: string[]; msg: string }) => `${d.loc?.slice(1).join(".") ?? ""}: ${d.msg}`).join("; ");
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  get: <T>(p: string) => request<T>("GET", p),
  post: <T>(p: string, b?: unknown) => request<T>("POST", p, b ?? {}),
  put: <T>(p: string, b: unknown) => request<T>("PUT", p, b),
  patch: <T>(p: string, b: unknown) => request<T>("PATCH", p, b),
  del: <T>(p: string) => request<T>("DELETE", p),
  upload: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<ImageRec>("POST", "/uploads", fd);
  },
};

export const imageUrl = (id: string) => `/api/images/${id}/file`;
export const thumbUrl = (id: string) => `/api/images/${id}/thumb`;
export const downloadUrl = (id: string) => `/api/images/${id}/file?download=1`;

export function formatBytes(n: number | null | undefined): string {
  if (!n) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  let v = n;
  while (v >= 1000 && i < u.length - 1) {
    v /= 1000;
    i++;
  }
  return `${v.toFixed(v < 10 && i > 0 ? 1 : 0)} ${u[i]}`;
}

export function formatDuration(s: number | null | undefined): string {
  if (s == null) return "";
  if (s < 60) return `${Math.round(s)}s`;
  const m = Math.floor(s / 60);
  return `${m}m ${Math.round(s % 60)}s`;
}

export const KIND_LABEL: Record<string, string> = {
  generate: "Generated",
  img2img: "Image to image",
  variation: "Variation",
  inpaint: "Inpaint",
  outpaint: "Outpaint",
  upscale: "Upscaled",
  enhance: "Enhanced",
  upload: "Upload",
};
