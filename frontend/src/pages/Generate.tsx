import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Dices, Recycle, Sparkles } from "lucide-react";
import { api, imageUrl, type ImageRec, type Job, type SystemInfo } from "../lib/api";
import { useJob, useModels, usePoll, useStoredState } from "../lib/hooks";
import { Canvas, FilmStrip, ImageActions } from "../components/Canvas";
import { ModelSelect } from "../components/ModelSelect";
import { Button, Field, Group, inputCls, Notice, PageHeader, Segmented, Select, Slider } from "../components/ui";

export const SAMPLERS = [
  { value: "dpmpp_2m_karras", label: "DPM++ 2M Karras" },
  { value: "dpmpp_2m", label: "DPM++ 2M" },
  { value: "euler_a", label: "Euler ancestral" },
  { value: "euler", label: "Euler" },
  { value: "unipc", label: "UniPC" },
  { value: "ddim", label: "DDIM" },
  { value: "lms", label: "LMS" },
  { value: "pndm", label: "PNDM" },
];

const SIZES_15 = [
  { value: "512x512", label: "1:1", title: "512 × 512" },
  { value: "512x768", label: "2:3", title: "512 × 768 portrait" },
  { value: "768x512", label: "3:2", title: "768 × 512 landscape" },
  { value: "768x768", label: "1:1 L", title: "768 × 768" },
  { value: "custom", label: "Custom" },
];
const SIZES_XL = [
  { value: "1024x1024", label: "1:1", title: "1024 × 1024" },
  { value: "832x1216", label: "2:3", title: "832 × 1216" },
  { value: "1216x832", label: "3:2", title: "1216 × 832" },
  { value: "custom", label: "Custom" },
];

const initial = {
  prompt: "",
  negative_prompt: "blurry, low quality, deformed, watermark, text",
  model_id: "",
  size: "512x512",
  width: 512,
  height: 512,
  steps: 25,
  cfg_scale: 7,
  seed: -1,
  batch_count: 1,
  sampler: "dpmpp_2m_karras",
};

export function Generate() {
  const [form, setForm] = useStoredState("generate", initial);
  const set = (patch: Partial<typeof initial>) => setForm((f) => ({ ...f, ...patch }));
  const { data: models } = useModels();
  const { data: info } = usePoll<SystemInfo>("/system/info", 0);
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<ImageRec[]>([]);
  const [selected, setSelected] = useState<ImageRec | null>(null);

  const { job, cancel, active } = useJob(jobId, (j: Job) => {
    const imgs = j.result?.images ?? [];
    if (imgs.length) setSelected(imgs[imgs.length - 1]);
  });

  // merge running job results + recent history
  useEffect(() => {
    api.get<{ items: ImageRec[] }>("/history?kind=generate&limit=24").then((r) => setResults(r.items));
  }, [job?.status]);
  useEffect(() => {
    const imgs = job?.result?.images;
    if (imgs?.length) setSelected(imgs[imgs.length - 1]);
  }, [job?.result?.images?.length]); // eslint-disable-line react-hooks/exhaustive-deps

  const modelRec = models?.installed.find((m) => m.id === form.model_id) ?? models?.installed.find((m) => m.id === models?.defaults.diffusion) ?? models?.installed.find((m) => m.kind === "diffusion" && m.family !== "sd15-inpaint");
  const isXL = modelRec?.family === "sdxl";
  const sizes = isXL ? SIZES_XL : SIZES_15;
  const maxRec = isXL ? 1216 : info?.profile.max_recommended_px ?? 768;
  const tooBig = Math.max(form.width, form.height) > maxRec;

  const strip = useMemo(() => {
    const live = job?.result?.images ?? [];
    const ids = new Set(live.map((i) => i.id));
    return [...[...live].reverse(), ...results.filter((r) => !ids.has(r.id))];
  }, [job?.result?.images, results]);

  const submit = async () => {
    setError(null);
    try {
      const r = await api.post<{ job_id: string }>("/generate", {
        prompt: form.prompt,
        negative_prompt: form.negative_prompt,
        model_id: form.model_id || null,
        width: form.width,
        height: form.height,
        steps: form.steps,
        cfg_scale: form.cfg_scale,
        seed: form.seed,
        batch_count: form.batch_count,
        sampler: form.sampler,
      });
      setSelected(null);
      setJobId(r.job_id);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <>
      <PageHeader title="Generate" subtitle="Describe an image and render it on your own GPU. Prompts never leave this computer." />
      <div className="flex flex-col gap-6 xl:flex-row">
        <form
          className="w-full shrink-0 space-y-6 xl:w-[400px]"
          onSubmit={(e) => {
            e.preventDefault();
            submit();
          }}
        >
          <Group title="Prompt">
            <textarea
              className={`${inputCls} min-h-[150px] resize-y text-[15px] leading-relaxed`}
              placeholder="A lighthouse on a basalt cliff at dusk, long exposure, soft fog over the sea"
              value={form.prompt}
              onChange={(e) => set({ prompt: e.target.value })}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                  e.preventDefault();
                  if (!active && form.prompt.trim()) submit();
                }
              }}
              aria-label="Prompt"
            />
            <Field label="Negative prompt" hint="Things to keep out of the image">
              <textarea className={`${inputCls} min-h-[64px] resize-y`} value={form.negative_prompt} onChange={(e) => set({ negative_prompt: e.target.value })} />
            </Field>
          </Group>

          <Group title="Model and size">
            <ModelSelect models={models} kind="diffusion" value={form.model_id} onChange={(v) => set({ model_id: v })} filter={(m) => m.family !== "sd15-inpaint"} />
            <Segmented
              value={sizes.some((s) => s.value === form.size) ? form.size : "custom"}
              onChange={(v) => {
                if (v === "custom") return set({ size: v });
                const [w, h] = v.split("x").map(Number);
                set({ size: v, width: w, height: h });
              }}
              options={sizes}
            />
            {form.size === "custom" && (
              <div className="grid grid-cols-2 gap-3">
                <Slider label="Width" value={form.width} min={256} max={2048} step={64} onChange={(v) => set({ width: v })} />
                <Slider label="Height" value={form.height} min={256} max={2048} step={64} onChange={(v) => set({ height: v })} />
              </div>
            )}
            <p className="text-xs text-faint">
              {form.width} × {form.height}. For bigger images, generate at this size and use Upscale.
            </p>
            {tooBig && (
              <Notice level="warn">
                Above {maxRec}px this model is slower, uses more memory and tends to repeat subjects. Generating smaller and upscaling usually looks better.
              </Notice>
            )}
          </Group>

          <Group title="Sampling">
            <Slider label="Steps" value={form.steps} min={1} max={80} onChange={(v) => set({ steps: v })} />
            <Slider label="Guidance (CFG)" value={form.cfg_scale} min={1} max={20} step={0.5} format={(v) => v.toFixed(1)} onChange={(v) => set({ cfg_scale: v })} hint="How strictly the image follows the prompt" />
            <Field label="Sampler">
              <Select value={form.sampler} onChange={(v) => set({ sampler: v })} options={SAMPLERS} />
            </Field>
            <Field label="Seed" hint="-1 picks a new random seed each time">
              <div className="flex gap-2">
                <input type="number" className={inputCls} value={form.seed} min={-1} onChange={(e) => set({ seed: Number(e.target.value) })} />
                <Button type="button" title="Random seed" aria-label="Random seed" onClick={() => set({ seed: -1 })}>
                  <Dices className="h-4 w-4" />
                </Button>
                <Button type="button" title="Reuse seed of selected image" aria-label="Reuse seed of selected image" disabled={selected?.seed == null} onClick={() => selected?.seed != null && set({ seed: selected.seed })}>
                  <Recycle className="h-4 w-4" />
                </Button>
              </div>
            </Field>
            <Slider label="Images" value={form.batch_count} min={1} max={8} onChange={(v) => set({ batch_count: v })} hint="Rendered one at a time to stay within GPU memory" />
          </Group>

          {error && <Notice level="error">{error}</Notice>}
          <Button type="submit" variant="primary" className="w-full py-3 text-[15px]" disabled={active || !form.prompt.trim()}>
            <Sparkles className="h-4 w-4" />
            {active ? "Generating…" : `Generate ${form.batch_count > 1 ? `${form.batch_count} images` : "image"}`}
          </Button>
          <p className="-mt-3 text-center text-xs text-faint">Ctrl + Enter in the prompt also starts it</p>
        </form>

        <div className="flex min-w-0 flex-1 flex-col gap-3">
          <Canvas
            job={job}
            onCancel={cancel}
            empty={<p className="max-w-sm text-center text-sm text-muted">Your image develops here. Write a prompt and press Generate.</p>}
          >
            {selected && !active ? <img src={imageUrl(selected.id)} alt={selected.prompt ?? ""} className="max-h-[calc(100vh-260px)] max-w-full rounded object-contain" /> : undefined}
          </Canvas>
          {selected && (
            <ImageActions
              img={selected}
              onFavorite={(v) => setSelected({ ...selected, favorite: v })}
              extra={
                <>
                  <Link className="rounded-md px-3 py-2 text-muted hover:bg-raised hover:text-paper" to={`/upscale?image=${selected.id}`}>
                    Upscale
                  </Link>
                  <Link className="rounded-md px-3 py-2 text-muted hover:bg-raised hover:text-paper" to={`/enhance?image=${selected.id}`}>
                    Enhance
                  </Link>
                  <Link className="rounded-md px-3 py-2 text-muted hover:bg-raised hover:text-paper" to={`/editor?image=${selected.id}`}>
                    Edit
                  </Link>
                  <Button variant="quiet" onClick={() => set({ prompt: selected.prompt ?? form.prompt, negative_prompt: selected.negative_prompt ?? "", seed: selected.seed ?? -1 })}>
                    Reuse settings
                  </Button>
                </>
              }
            />
          )}
          <FilmStrip images={strip} selected={selected?.id} onSelect={setSelected} />
        </div>
      </div>
    </>
  );
}
