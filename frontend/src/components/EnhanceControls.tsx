import type { ReactNode } from "react";
import type { ModelsResponse } from "../lib/api";
import { ModelSelect } from "./ModelSelect";
import { Slider, Toggle } from "./ui";

export interface EnhanceOps {
  denoise: { enabled: boolean; strength: number };
  detail: { enabled: boolean; strength: number; model_id: string | null };
  face: { enabled: boolean; strength: number; fidelity: number; model_id: string | null };
  color: { enabled: boolean; strength: number };
  contrast: { enabled: boolean; auto: boolean; contrast: number; brightness: number; saturation: number; gamma: number };
  texture: { enabled: boolean; strength: number };
  sharpen: { enabled: boolean; amount: number; radius: number };
}

export const defaultEnhance: EnhanceOps = {
  denoise: { enabled: false, strength: 0.4 },
  detail: { enabled: false, strength: 0.6, model_id: null },
  face: { enabled: false, strength: 0.8, fidelity: 0.5, model_id: null },
  color: { enabled: false, strength: 0.6 },
  contrast: { enabled: false, auto: true, contrast: 0, brightness: 0, saturation: 0, gamma: 1 },
  texture: { enabled: false, strength: 0.4 },
  sharpen: { enabled: false, amount: 0.5, radius: 1.2 },
};

const pct = (v: number) => `${Math.round(v * 100)}%`;
const signed = (v: number) => `${v > 0 ? "+" : ""}${Math.round(v * 100)}`;

export function EnhanceControls({ ops, setOps, models }: { ops: EnhanceOps; setOps: (o: EnhanceOps) => void; models: ModelsResponse | null }) {
  const set = <K extends keyof EnhanceOps>(k: K, patch: Partial<EnhanceOps[K]>) =>
    setOps({ ...ops, [k]: { ...ops[k], ...patch } });
  const faceModel = models?.installed.find((m) => m.id === ops.face.model_id) ?? models?.installed.find((m) => m.kind === "face" && m.family !== "yunet");
  const hasDetector = models?.installed.some((m) => m.family === "yunet");

  return (
    <div className="space-y-2">
      <Row ops={ops} set={set} k="denoise" label="Noise reduction" hint="Removes sensor and JPEG noise">
        <Slider label="Strength" value={ops.denoise.strength} min={0} max={1} step={0.05} format={pct} onChange={(v) => set("denoise", { strength: v })} />
      </Row>
      <Row ops={ops} set={set} k="detail" label="Detail recovery" hint="Runs an AI upscaler and folds it back to the original size">
        <Slider label="Strength" value={ops.detail.strength} min={0} max={1} step={0.05} format={pct} onChange={(v) => set("detail", { strength: v })} />
        <ModelSelect models={models} kind="upscaler" value={ops.detail.model_id ?? ""} onChange={(v) => set("detail", { model_id: v || null })} />
      </Row>
      <Row ops={ops} set={set} k="face" label="Face enhancement" hint="Restores faces with GFPGAN or CodeFormer">
        <ModelSelect models={models} kind="face" value={ops.face.model_id ?? ""} onChange={(v) => set("face", { model_id: v || null })} />
        <Slider label="Blend" value={ops.face.strength} min={0} max={1} step={0.05} format={pct} onChange={(v) => set("face", { strength: v })} />
        {faceModel?.family === "codeformer" && (
          <Slider
            label="Fidelity"
            value={ops.face.fidelity}
            min={0}
            max={1}
            step={0.05}
            format={pct}
            hint="Low values look cleaner; high values stay closer to the original face"
            onChange={(v) => set("face", { fidelity: v })}
          />
        )}
        {models && !hasDetector && <p className="text-xs text-warn">Install the YuNet face detector for better face alignment.</p>}
      </Row>
      <Row ops={ops} set={set} k="color" label="Color correction" hint="Neutral white balance and balanced levels">
        <Slider label="Strength" value={ops.color.strength} min={0} max={1} step={0.05} format={pct} onChange={(v) => set("color", { strength: v })} />
      </Row>
      <Row ops={ops} set={set} k="contrast" label="Contrast and tone" hint="Auto contrast plus manual adjustments">
        <Toggle checked={ops.contrast.auto} onChange={(v) => set("contrast", { auto: v })} label="Auto contrast" />
        <Slider label="Contrast" value={ops.contrast.contrast} min={-1} max={1} step={0.05} format={signed} onChange={(v) => set("contrast", { contrast: v })} />
        <Slider label="Brightness" value={ops.contrast.brightness} min={-1} max={1} step={0.05} format={signed} onChange={(v) => set("contrast", { brightness: v })} />
        <Slider label="Saturation" value={ops.contrast.saturation} min={-1} max={1} step={0.05} format={signed} onChange={(v) => set("contrast", { saturation: v })} />
        <Slider label="Gamma" value={ops.contrast.gamma} min={0.4} max={2.5} step={0.05} format={(v) => v.toFixed(2)} onChange={(v) => set("contrast", { gamma: v })} />
      </Row>
      <Row ops={ops} set={set} k="texture" label="Texture enhancement" hint="Boosts local contrast and fine texture">
        <Slider label="Strength" value={ops.texture.strength} min={0} max={1} step={0.05} format={pct} onChange={(v) => set("texture", { strength: v })} />
      </Row>
      <Row ops={ops} set={set} k="sharpen" label="Sharpening" hint="Unsharp mask, applied last">
        <Slider label="Amount" value={ops.sharpen.amount} min={0} max={2} step={0.05} format={pct} onChange={(v) => set("sharpen", { amount: v })} />
        <Slider label="Radius" value={ops.sharpen.radius} min={0.3} max={5} step={0.1} format={(v) => `${v.toFixed(1)} px`} onChange={(v) => set("sharpen", { radius: v })} />
      </Row>
    </div>
  );
}

function Row({
  ops,
  set,
  k,
  label,
  hint,
  children,
}: {
  ops: EnhanceOps;
  set: (k: keyof EnhanceOps, patch: { enabled: boolean }) => void;
  k: keyof EnhanceOps;
  label: string;
  hint: string;
  children?: ReactNode;
}) {
  return (
    <div className="space-y-3 rounded-md border border-line p-3">
      <Toggle checked={ops[k].enabled} onChange={(v) => set(k, { enabled: v })} label={label} hint={hint} />
      {ops[k].enabled && children && <div className="space-y-3 pl-12">{children}</div>}
    </div>
  );
}

export const anyEnabled = (o: EnhanceOps) => Object.values(o).some((v) => v.enabled);
