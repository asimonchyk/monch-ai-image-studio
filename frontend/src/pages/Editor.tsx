import { useEffect, useMemo, useRef, useState } from "react";
import { Brush } from "lucide-react";
import { api, imageUrl, type ImageRec, type SystemInfo } from "../lib/api";
import { useJob, useModels, usePoll, useStoredState } from "../lib/hooks";
import { useSourceImage } from "../lib/useSource";
import { Canvas, FilmStrip, ImageActions } from "../components/Canvas";
import { CompareSlider } from "../components/CompareSlider";
import { ImageSource } from "../components/ImageSource";
import { MaskPainter, type MaskHandle } from "../components/MaskPainter";
import { ModelSelect } from "../components/ModelSelect";
import { Button, Field, Group, inputCls, Notice, PageHeader, Segmented, Select, Slider } from "../components/ui";
import { SAMPLERS } from "./Generate";

type Mode = "img2img" | "variation" | "inpaint" | "outpaint";

const STYLES: { value: string; label: string; prompt: string }[] = [
  { value: "", label: "No style", prompt: "" },
  { value: "photo", label: "Cinematic photo", prompt: "cinematic photograph, 35mm, shallow depth of field, natural light, highly detailed" },
  { value: "oil", label: "Oil painting", prompt: "oil painting on canvas, visible brush strokes, rich color, classical composition" },
  { value: "watercolor", label: "Watercolor", prompt: "watercolor painting, soft washes, paper texture, delicate lines" },
  { value: "sketch", label: "Pencil sketch", prompt: "graphite pencil sketch, cross-hatching, monochrome, paper grain" },
  { value: "anime", label: "Anime", prompt: "anime illustration, clean line art, cel shading, vibrant colors" },
  { value: "3d", label: "3D render", prompt: "3d render, octane, studio lighting, subsurface scattering, high detail" },
  { value: "pixel", label: "Pixel art", prompt: "pixel art, 16-bit, limited palette, crisp pixels" },
];

const MODE_INFO: Record<Mode, string> = {
  img2img: "Repaint the whole image following your prompt. Strength sets how far it may move from the original.",
  variation: "Make new takes on the image that keep its composition and colors.",
  inpaint: "Paint a mask and regenerate only that area.",
  outpaint: "Extend the canvas beyond its edges and let the model fill the new space.",
};

const initial = {
  mode: "img2img" as Mode,
  prompt: "",
  negative_prompt: "blurry, low quality, deformed, watermark",
  style: "",
  model_id: "",
  strength: 0.6,
  steps: 30,
  cfg_scale: 7,
  seed: -1,
  batch_count: 1,
  sampler: "dpmpp_2m_karras",
  max_side: 0,
  mask_blur: 8,
  inpaint_area: "whole" as "whole" | "masked",
  out: { left: 0, right: 128, top: 0, bottom: 0 },
};

export function Editor() {
  const [src, setSrc] = useSourceImage();
  const [form, setForm] = useStoredState("editor", initial);
  const set = (p: Partial<typeof initial>) => setForm((f) => ({ ...f, ...p }));
  const { data: models } = useModels();
  const { data: info } = usePoll<SystemInfo>("/system/info", 0);
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<ImageRec | null>(null);
  const mask = useRef<MaskHandle>(null);
  const { job, cancel, active } = useJob(jobId, (j) => {
    const imgs = j.result?.images ?? [];
    if (imgs.length) setSelected(imgs[imgs.length - 1]);
  });
  useEffect(() => setSelected(null), [src?.id, form.mode]);

  const hasInpaintModel = models?.installed.some((m) => m.family === "sd15-inpaint");
  const results = useMemo(() => [...(job?.result?.images ?? [])].reverse(), [job?.result?.images]);
  const style = STYLES.find((s) => s.value === form.style);

  const submit = async () => {
    if (!src) return;
    setError(null);
    let mask_image: string | null = null;
    if (form.mode === "inpaint") {
      mask_image = mask.current?.exportMask() ?? null;
      if (!mask_image) return setError("Paint over the area you want to change first.");
    }
    const prompt = [form.prompt.trim(), form.mode !== "inpaint" && form.mode !== "outpaint" ? style?.prompt : ""].filter(Boolean).join(", ");
    try {
      const r = await api.post<{ job_id: string }>("/img2img", {
        image_id: src.id,
        mode: form.mode,
        prompt,
        negative_prompt: form.negative_prompt,
        model_id: form.model_id || null,
        strength: form.mode === "inpaint" || form.mode === "outpaint" ? Math.max(form.strength, 0.75) : form.strength,
        steps: form.steps,
        cfg_scale: form.cfg_scale,
        seed: form.seed,
        batch_count: form.batch_count,
        sampler: form.sampler,
        max_side: form.max_side || null,
        mask_image,
        mask_blur: form.mask_blur,
        inpaint_area: form.inpaint_area,
        outpaint: form.mode === "outpaint" ? form.out : null,
      });
      setSelected(null);
      setJobId(r.job_id);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const showCompare = selected && src && !active && (form.mode === "img2img" || form.mode === "variation" || form.mode === "inpaint");

  return (
    <>
      <PageHeader title="Image editor" subtitle="Transform, vary, inpaint and outpaint an existing image with Stable Diffusion." />
      <div className="flex flex-col gap-6 xl:flex-row">
        <div className="w-full shrink-0 space-y-6 xl:w-[400px]">
          <Group title="Image">
            <ImageSource value={src} onChange={setSrc} />
          </Group>
          <Group title="Edit">
            <Segmented
              value={form.mode}
              onChange={(mode) => set({ mode, strength: mode === "variation" ? 0.5 : mode === "img2img" ? 0.6 : 1 })}
              options={[
                { value: "img2img", label: "Transform" },
                { value: "variation", label: "Variations" },
                { value: "inpaint", label: "Inpaint" },
                { value: "outpaint", label: "Outpaint" },
              ]}
            />
            <p className="text-sm text-muted">{MODE_INFO[form.mode]}</p>
            {(form.mode === "inpaint" || form.mode === "outpaint") && models && !hasInpaintModel && (
              <Notice level="info">Install “Stable Diffusion 1.5 Inpainting” in the Model Manager for much cleaner results. The regular model works, with visible edges more often.</Notice>
            )}
            <textarea
              className={`${inputCls} min-h-[96px] resize-y`}
              placeholder={form.mode === "variation" ? "Optional: leave empty to reuse the image's original prompt" : form.mode === "inpaint" ? "What should appear in the painted area" : "Describe the result"}
              value={form.prompt}
              onChange={(e) => set({ prompt: e.target.value })}
              aria-label="Prompt"
            />
            {(form.mode === "img2img" || form.mode === "variation") && (
              <Field label="Style">
                <Select value={form.style} onChange={(v) => set({ style: v })} options={STYLES.map((s) => ({ value: s.value, label: s.label }))} />
              </Field>
            )}
            <Field label="Negative prompt">
              <input className={inputCls} value={form.negative_prompt} onChange={(e) => set({ negative_prompt: e.target.value })} />
            </Field>
            {form.mode === "outpaint" && (
              <div className="grid grid-cols-2 gap-3">
                {(["left", "right", "top", "bottom"] as const).map((side) => (
                  <Slider key={side} label={side[0].toUpperCase() + side.slice(1)} value={form.out[side]} min={0} max={512} step={32} format={(v) => `${v}px`} onChange={(v) => set({ out: { ...form.out, [side]: v } })} />
                ))}
              </div>
            )}
            {form.mode === "inpaint" && (
              <>
                <Segmented
                  value={form.inpaint_area}
                  onChange={(v) => set({ inpaint_area: v })}
                  options={[
                    { value: "whole", label: "Whole image", title: "Process the full image at working resolution" },
                    { value: "masked", label: "Masked area only", title: "Crop around the mask; more detail for small areas" },
                  ]}
                />
                <Slider label="Mask edge softness" value={form.mask_blur} min={0} max={48} format={(v) => `${v}px`} onChange={(v) => set({ mask_blur: v })} />
              </>
            )}
            {form.mode !== "outpaint" && (
              <Slider label={form.mode === "inpaint" ? "Denoising strength" : "Strength"} value={form.strength} min={0.05} max={1} step={0.05} format={(v) => `${Math.round(v * 100)}%`} onChange={(v) => set({ strength: v })} hint={form.mode === "inpaint" ? undefined : "Low keeps the original; high follows the prompt"} />
            )}
          </Group>
          <Group title="Model and sampling">
            <ModelSelect models={models} kind="diffusion" value={form.model_id} onChange={(v) => set({ model_id: v })} filter={form.mode === "img2img" || form.mode === "variation" ? (m) => m.family !== "sd15-inpaint" : undefined} />
            <Field label="Working resolution" hint="The image is processed at this size (long edge). Upscale the result afterwards.">
              <Select
                value={String(form.max_side)}
                onChange={(v) => set({ max_side: Number(v) })}
                options={[{ value: "0", label: `Automatic (${info?.profile.max_recommended_px ?? 768}px)` }, ...[512, 640, 768, 1024].map((v) => ({ value: String(v), label: `${v}px` }))]}
              />
            </Field>
            <Slider label="Steps" value={form.steps} min={5} max={80} onChange={(v) => set({ steps: v })} />
            <Slider label="Guidance (CFG)" value={form.cfg_scale} min={1} max={20} step={0.5} format={(v) => v.toFixed(1)} onChange={(v) => set({ cfg_scale: v })} />
            <Field label="Sampler">
              <Select value={form.sampler} onChange={(v) => set({ sampler: v })} options={SAMPLERS} />
            </Field>
            <Field label="Seed" hint="-1 for random">
              <input type="number" className={inputCls} value={form.seed} min={-1} onChange={(e) => set({ seed: Number(e.target.value) })} />
            </Field>
            <Slider label="Images" value={form.batch_count} min={1} max={8} onChange={(v) => set({ batch_count: v })} />
          </Group>
          {error && <Notice level="error">{error}</Notice>}
          <Button variant="primary" className="w-full py-3 text-[15px]" disabled={!src || active} onClick={submit}>
            <Brush className="h-4 w-4" /> {active ? "Working…" : { img2img: "Transform image", variation: "Make variations", inpaint: "Inpaint", outpaint: "Outpaint" }[form.mode]}
          </Button>
        </div>
        <div className="flex min-w-0 flex-1 flex-col gap-3">
          <Canvas job={job} onCancel={cancel} empty={<p className="text-sm text-muted">Add an image to start editing.</p>}>
            {selected && !active ? (
              showCompare ? (
                <CompareSlider before={imageUrl(src!.id)} after={imageUrl(selected.id)} labels={["Original", "Edited"]} />
              ) : (
                <img src={imageUrl(selected.id)} alt="Result" className="max-h-[calc(100vh-260px)] max-w-full object-contain" />
              )
            ) : src && !active ? (
              form.mode === "inpaint" ? (
                <MaskPainter ref={mask} src={imageUrl(src.id)} width={src.width} height={src.height} />
              ) : form.mode === "outpaint" ? (
                <OutpaintPreview src={src} out={form.out} />
              ) : (
                <img src={imageUrl(src.id)} alt="Original" className="max-h-[calc(100vh-260px)] max-w-full object-contain" />
              )
            ) : undefined}
          </Canvas>
          {selected && !active && (
            <ImageActions
              img={selected}
              onFavorite={(v) => setSelected({ ...selected, favorite: v })}
              extra={
                <Button variant="quiet" onClick={() => setSrc(selected)}>
                  Keep editing this result
                </Button>
              }
            />
          )}
          <FilmStrip images={results} selected={selected?.id} onSelect={setSelected} />
        </div>
      </div>
    </>
  );
}

function OutpaintPreview({ src, out }: { src: ImageRec; out: { left: number; right: number; top: number; bottom: number } }) {
  const W = src.width + out.left + out.right;
  const H = src.height + out.top + out.bottom;
  return (
    <div className="relative max-h-[calc(100vh-280px)] max-w-full" style={{ aspectRatio: `${W} / ${H}`, height: "min(calc(100vh - 280px), 70vh)" }}>
      <div className="absolute inset-0 rounded border-2 border-dashed border-safelight/60 bg-safelight/5" />
      <img
        src={imageUrl(src.id)}
        alt="Original"
        className="absolute"
        style={{ left: `${(out.left / W) * 100}%`, top: `${(out.top / H) * 100}%`, width: `${(src.width / W) * 100}%`, height: `${(src.height / H) * 100}%` }}
      />
      <span className="absolute bottom-2 right-2 rounded bg-ink/80 px-2 py-0.5 text-xs">
        {W} × {H}
      </span>
    </div>
  );
}
