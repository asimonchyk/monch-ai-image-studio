import { Link } from "react-router-dom";
import type { InstalledModel, ModelsResponse } from "../lib/api";
import { Select } from "./ui";

/** Dropdown of installed models of one kind; empty value = use the default. */
export function ModelSelect({
  models,
  kind,
  value,
  onChange,
  filter,
}: {
  models: ModelsResponse | null;
  kind: InstalledModel["kind"];
  value: string;
  onChange: (v: string) => void;
  filter?: (m: InstalledModel) => boolean;
}) {
  const list = (models?.installed ?? []).filter((m) => m.kind === kind && m.family !== "yunet" && (!filter || filter(m)));
  if (models && !list.length) {
    return (
      <p className="rounded-md border border-dashed border-line px-3 py-2 text-sm text-muted">
        No {kind === "diffusion" ? "image model" : kind === "upscaler" ? "upscaler" : "face model"} installed.{" "}
        <Link to="/models" className="text-safelight underline-offset-2 hover:underline">
          Open the Model Manager
        </Link>
      </p>
    );
  }
  const def = models?.defaults[kind];
  const defName = list.find((m) => m.id === def)?.name;
  return (
    <Select
      value={value}
      onChange={onChange}
      options={[
        { value: "", label: defName ? `Default (${defName})` : "Automatic" },
        ...list.map((m) => ({
          value: m.id,
          label: `${m.name}${m.scale ? ` · ${m.scale}x` : ""}${m.compatibility?.level === "limited" ? " (slow on this GPU)" : ""}`,
        })),
      ]}
    />
  );
}
