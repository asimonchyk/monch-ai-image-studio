import { useEffect, useState } from "react";
import { api, type Preferences, type Profile, type SystemInfo } from "../lib/api";
import { usePoll } from "../lib/hooks";
import { Button, Field, Group, Notice, PageHeader, Select, Slider, Toggle } from "../components/ui";

export function SettingsPage() {
  const [prefs, setPrefs] = useState<Preferences | null>(null);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { data: info } = usePoll<SystemInfo>("/system/info", 0);

  useEffect(() => {
    api.get<{ preferences: Preferences; profile: Profile }>("/settings").then((r) => (setPrefs(r.preferences), setProfile(r.profile)));
  }, []);

  const update = async (patch: Partial<Preferences>) => {
    setError(null);
    try {
      const r = await api.put<{ preferences: Preferences; profile: Profile }>("/settings", patch);
      setPrefs(r.preferences);
      setProfile(r.profile);
      setSaved("Saved");
      window.setTimeout(() => setSaved(null), 1500);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  if (!prefs) return <PageHeader title="Settings" />;
  const auto = (v: string | undefined) => (v ? `Automatic (${v})` : "Automatic");

  return (
    <>
      <PageHeader title="Settings" subtitle="Defaults are chosen from your hardware. Override them only if you run into problems." actions={saved && <span className="text-sm text-ok">{saved}</span>} />
      {error && (
        <div className="mb-4">
          <Notice level="error">{error}</Notice>
        </div>
      )}
      <div className="grid max-w-5xl gap-10 lg:grid-cols-2">
        <div className="space-y-8">
          <Group title="Processing device">
            <Field label="Device" hint="CPU works everywhere but is many times slower.">
              <Select
                value={prefs.device}
                onChange={(v) => update({ device: v })}
                options={[
                  { value: "auto", label: auto(profile?.device === "cuda" ? "GPU" : "CPU") },
                  { value: "cuda", label: "NVIDIA GPU (CUDA)" },
                  { value: "cpu", label: "CPU only" },
                ]}
              />
            </Field>
            <Field label="Precision" hint="FP16 halves memory use. Choose FP32 if you get black images.">
              <Select
                value={prefs.precision}
                onChange={(v) => update({ precision: v })}
                options={[
                  { value: "auto", label: auto(profile?.precision.toUpperCase()) },
                  { value: "fp16", label: "FP16 (half)" },
                  { value: "fp32", label: "FP32 (full)" },
                ]}
              />
            </Field>
            <Field label="Thermal pause" hint="Jobs pause between steps while the GPU is at or above this temperature, and resume once it has cooled 5°C.">
              <Select
                value={String(prefs.thermal_limit_c)}
                onChange={(v) => update({ thermal_limit_c: Number(v) })}
                options={[{ value: "0", label: "Off (the GPU's own protection still applies)" }, ...[78, 80, 83, 85, 88].map((t) => ({ value: String(t), label: `Pause at ${t}°C` }))]}
              />
            </Field>
            <Toggle checked={prefs.cpu_fallback} onChange={(v) => update({ cpu_fallback: v })} label="Fall back to the CPU" hint="When the GPU runs out of memory even at the smallest upscale tile" />
          </Group>

          <Group title="Memory">
            <Field label="CPU offloading" hint="Moves model parts to system RAM between steps. Slower, but lets bigger models run on small GPUs.">
              <Select
                value={prefs.offload}
                onChange={(v) => update({ offload: v })}
                options={[
                  { value: "auto", label: auto(profile?.offload === "none" ? "off" : profile?.offload) },
                  { value: "none", label: "Off: whole model on the GPU" },
                  { value: "model", label: "Model offload: moderate savings" },
                  { value: "sequential", label: "Sequential offload: lowest memory, slowest" },
                ]}
              />
            </Field>
            <Field label="Attention slicing" hint="Lowers peak memory during generation at a small speed cost.">
              <Select
                value={prefs.attention_slicing}
                onChange={(v) => update({ attention_slicing: v })}
                options={[
                  { value: "auto", label: auto(profile?.attention_slicing ? "on" : "off") },
                  { value: "on", label: "On" },
                  { value: "off", label: "Off" },
                ]}
              />
            </Field>
            <Toggle checked={prefs.vae_tiling} onChange={(v) => update({ vae_tiling: v })} label="Tiled VAE decoding" hint="Prevents memory spikes when decoding large images" />
            <Toggle checked={prefs.keep_models_loaded} onChange={(v) => update({ keep_models_loaded: v })} label="Keep models loaded between jobs" hint="Faster repeat jobs; turn off to free memory after every job" />
            <Button
              onClick={async () => {
                try {
                  await api.post("/models/unload");
                  setSaved("Models unloaded");
                } catch (e) {
                  setError((e as Error).message);
                }
              }}
            >
              Unload all models now
            </Button>
          </Group>
        </div>

        <div className="space-y-8">
          <Group title="Upscaling">
            <Field label="Default tile size" hint="0 means automatic, based on free GPU memory.">
              <Select
                value={String(prefs.tile_size)}
                onChange={(v) => update({ tile_size: Number(v) })}
                options={[{ value: "0", label: `Automatic (about ${profile?.upscale_tile ?? 256}px)` }, ...[128, 192, 256, 384, 512, 768].map((t) => ({ value: String(t), label: `${t} px` }))]}
              />
            </Field>
            <Slider label="Default tile overlap" value={prefs.tile_overlap} min={8} max={128} step={4} format={(v) => `${v} px`} onChange={(v) => setPrefs({ ...prefs, tile_overlap: v })} />
            <Button onClick={() => update({ tile_overlap: prefs.tile_overlap })}>Save overlap</Button>
          </Group>

          <Group title="Library">
            <Toggle checked={prefs.embed_metadata} onChange={(v) => update({ embed_metadata: v })} label="Embed prompt and settings in PNG files" hint="Turn off before sharing images if you want to keep prompts private" />
          </Group>

          <Group title="Privacy and storage">
            <ul className="space-y-1.5 text-sm text-muted">
              <li>
                Server address: <span className="text-paper">{info?.bind}</span> (this computer only)
              </li>
              <li>
                Data folder: <span className="break-all text-paper">{info?.data_dir}</span>
              </li>
              <li>Telemetry: off. Images and prompts never leave this computer.</li>
              <li>Internet use: only when you approve a model download.</li>
            </ul>
          </Group>
          <p className="text-xs text-faint">Version {info?.version}</p>
        </div>
      </div>
    </>
  );
}
