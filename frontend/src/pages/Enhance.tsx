import { useState } from "react";
import { Wand2 } from "lucide-react";
import { api, imageUrl, type ImageRec } from "../lib/api";
import { useJob, useModels, useStoredState } from "../lib/hooks";
import { useSourceImage } from "../lib/useSource";
import { Canvas, ImageActions } from "../components/Canvas";
import { CompareSlider } from "../components/CompareSlider";
import { anyEnabled, defaultEnhance, EnhanceControls } from "../components/EnhanceControls";
import { ImageSource } from "../components/ImageSource";
import { Button, Group, Notice, PageHeader, Toggle } from "../components/ui";

export function Enhance() {
  const [src, setSrc] = useSourceImage();
  const [state, setState] = useStoredState("enhance", { ops: defaultEnhance, cpu: false });
  const { data: models } = useModels();
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ImageRec | null>(null);
  const { job, cancel, active } = useJob(jobId, (j) => setResult(j.result?.images?.[0] ?? null));

  const submit = async () => {
    if (!src) return;
    setError(null);
    setResult(null);
    try {
      const r = await api.post<{ job_id: string }>("/enhance", { image_id: src.id, operations: state.ops, device: state.cpu ? "cpu" : "auto" });
      setJobId(r.job_id);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <>
      <PageHeader title="Enhance" subtitle="Clean up and refine an image. Turn on only the steps you need; they run in the order listed." />
      <div className="flex flex-col gap-6 xl:flex-row">
        <div className="w-full shrink-0 space-y-6 xl:w-[400px]">
          <Group title="Image">
            <ImageSource value={src} onChange={(i) => (setSrc(i), setResult(null))} />
          </Group>
          <Group title="Steps">
            <EnhanceControls ops={state.ops} setOps={(ops) => setState((s) => ({ ...s, ops }))} models={models} />
            <Toggle checked={state.cpu} onChange={(cpu) => setState((s) => ({ ...s, cpu }))} label="Use CPU only" />
          </Group>
          {error && <Notice level="error">{error}</Notice>}
          <Button variant="primary" className="w-full py-3 text-[15px]" disabled={!src || active || !anyEnabled(state.ops)} onClick={submit}>
            <Wand2 className="h-4 w-4" /> {active ? "Enhancing…" : "Enhance image"}
          </Button>
          {result && job?.result?.applied && <p className="text-xs text-muted">Applied: {job.result.applied.join(", ")}</p>}
        </div>
        <div className="flex min-w-0 flex-1 flex-col gap-3">
          <Canvas job={job} onCancel={cancel} empty={src ? <img src={imageUrl(src.id)} alt="Original" className="max-h-[calc(100vh-260px)] max-w-full object-contain" /> : <p className="text-sm text-muted">Add an image to enhance.</p>}>
            {result && src && !active ? <CompareSlider before={imageUrl(src.id)} after={imageUrl(result.id)} labels={["Original", "Enhanced"]} /> : undefined}
          </Canvas>
          {result && !active && <ImageActions img={result} onFavorite={(v) => setResult({ ...result, favorite: v })} />}
        </div>
      </div>
    </>
  );
}
