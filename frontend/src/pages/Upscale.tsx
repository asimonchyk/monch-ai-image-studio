import { useState } from "react";
import { Maximize2 } from "lucide-react";
import { api, imageUrl, type ImageRec } from "../lib/api";
import { useJob, useModels, useStoredState } from "../lib/hooks";
import { useSourceImage } from "../lib/useSource";
import { Canvas, ImageActions } from "../components/Canvas";
import { CompareSlider } from "../components/CompareSlider";
import { anyEnabled, defaultEnhance, EnhanceControls } from "../components/EnhanceControls";
import { ImageSource } from "../components/ImageSource";
import { ModelSelect } from "../components/ModelSelect";
import { Button, Field, Group, Notice, PageHeader, Segmented, Select, Slider, Toggle } from "../components/ui";

const TARGETS = { "2k": 2048, "4k": 3840, "8k": 7680 } as const;

const initial = {
  model_id: "",
  mode: "factor" as "factor" | "resolution",
  factor: 4,
  target: "4k" as keyof typeof TARGETS,
  tile_size: 0,
  tile_overlap: 32,
  device: "auto" as "auto" | "cpu",
  useEnhance: false,
  enhance: defaultEnhance,
};

export function Upscale() {
  const [src, setSrc] = useSourceImage();
  const [form, setForm] = useStoredState("upscale", initial);
  const set = (p: Partial<typeof initial>) => setForm((f) => ({ ...f, ...p }));
  const { data: models } = useModels();
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ImageRec | null>(null);
  const { job, cancel, active } = useJob(jobId, (j) => setResult(j.result?.images?.[0] ?? null));

  const out = (() => {
    if (!src) return null;
    const r = form.mode === "factor" ? form.factor : TARGETS[form.target] / Math.max(src.width, src.height);
    return { w: Math.round(src.width * r), h: Math.round(src.height * r), r };
  })();
  const notLarger = out && out.r <= 1;
  const mp = out ? (out.w * out.h) / 1e6 : 0;

  const submit = async () => {
    if (!src) return;
    setError(null);
    setResult(null);
    try {
      const r = await api.post<{ job_id: string }>("/upscale", {
        image_id: src.id,
        model_id: form.model_id || null,
        mode: form.mode,
        factor: form.factor,
        target: form.target,
        tile_size: form.tile_size,
        tile_overlap: form.tile_overlap,
        device: form.device,
        enhance: form.useEnhance && anyEnabled(form.enhance) ? form.enhance : null,
      });
      setJobId(r.job_id);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <>
      <PageHeader title="Upscale" subtitle="Enlarge images to 2K, 4K or 8K with Real-ESRGAN class models. Large images are processed in tiles so they fit in GPU memory." />
      <div className="flex flex-col gap-6 xl:flex-row">
        <div className="w-full shrink-0 space-y-6 xl:w-[400px]">
          <Group title="Image">
            <ImageSource value={src} onChange={(i) => (setSrc(i), setResult(null))} />
          </Group>
          <Group title="Output">
            <ModelSelect models={models} kind="upscaler" value={form.model_id} onChange={(v) => set({ model_id: v })} />
            <Segmented
              value={form.mode}
              onChange={(v) => set({ mode: v })}
              options={[
                { value: "factor", label: "By factor" },
                { value: "resolution", label: "To resolution" },
              ]}
            />
            {form.mode === "factor" ? (
              <Segmented value={form.factor} onChange={(v) => set({ factor: v })} options={[2, 3, 4, 8].map((f) => ({ value: f, label: `${f}×` }))} />
            ) : (
              <Segmented
                value={form.target}
                onChange={(v) => set({ target: v })}
                options={(Object.keys(TARGETS) as (keyof typeof TARGETS)[]).map((k) => ({ value: k, label: k.toUpperCase(), title: `${TARGETS[k]} px on the long edge` }))}
              />
            )}
            {out && (
              <p className="text-sm text-muted">
                {src!.width} × {src!.height} <span className="text-faint">to</span> <span className="text-paper">{out.w} × {out.h}</span> ({mp.toFixed(1)} MP)
              </p>
            )}
            {notLarger && <Notice level="warn">The image is already at least this large. Choose a bigger target.</Notice>}
            {mp > 40 && <Notice level="info">Very large output: this can take several minutes and needs about {Math.ceil((mp * 16) / 1000)} GB of system memory.</Notice>}
          </Group>

          <Group title="Processing">
            <Field label="Tile size" hint="Automatic picks the largest tile your free GPU memory allows, and halves it if memory runs out.">
              <Select
                value={String(form.tile_size)}
                onChange={(v) => set({ tile_size: Number(v) })}
                options={[{ value: "0", label: "Automatic" }, ...[128, 192, 256, 384, 512, 768].map((t) => ({ value: String(t), label: `${t} px` }))]}
              />
            </Field>
            <Slider label="Tile overlap" value={form.tile_overlap} min={8} max={96} step={4} format={(v) => `${v} px`} onChange={(v) => set({ tile_overlap: v })} hint="Wider overlap hides seams better but is slower" />
            <Toggle checked={form.device === "cpu"} onChange={(v) => set({ device: v ? "cpu" : "auto" })} label="Use CPU only" hint="Much slower; for when the GPU is busy or unavailable" />
          </Group>

          <Group title="Enhancement">
            <Toggle checked={form.useEnhance} onChange={(v) => set({ useEnhance: v })} label="Enhance after upscaling" hint="Face restoration, sharpening, color and more" />
            {form.useEnhance && <EnhanceControls ops={form.enhance} setOps={(o) => set({ enhance: o })} models={models} />}
          </Group>

          {error && <Notice level="error">{error}</Notice>}
          <Button variant="primary" className="w-full py-3 text-[15px]" disabled={!src || active || !!notLarger} onClick={submit}>
            <Maximize2 className="h-4 w-4" /> {active ? "Upscaling…" : "Upscale image"}
          </Button>
        </div>

        <div className="flex min-w-0 flex-1 flex-col gap-3">
          <Canvas job={job} onCancel={cancel} empty={src ? <img src={imageUrl(src.id)} alt="Original" className="max-h-[calc(100vh-260px)] max-w-full object-contain" /> : <p className="text-sm text-muted">Add an image to upscale.</p>}>
            {result && src && !active ? <CompareSlider before={imageUrl(src.id)} after={imageUrl(result.id)} labels={["Original", `${result.width} × ${result.height}`]} /> : undefined}
          </Canvas>
          {result && !active && <ImageActions img={result} onFavorite={(v) => setResult({ ...result, favorite: v })} />}
        </div>
      </div>
    </>
  );
}
