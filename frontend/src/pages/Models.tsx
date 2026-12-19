import { useEffect, useRef, useState } from "react";
import { Download, FolderInput, Loader2, Trash2, Upload } from "lucide-react";
import { api, formatBytes, type CatalogModel, type InstalledModel, type Job } from "../lib/api";
import { useModels } from "../lib/hooks";
import { Button, cx, inputCls, Notice, PageHeader, Segmented, Select } from "../components/ui";

const KINDS = [
  { value: "diffusion", label: "Image models" },
  { value: "upscaler", label: "Upscalers" },
  { value: "face", label: "Face restoration" },
] as const;
type Kind = (typeof KINDS)[number]["value"];

const levelCls = { compatible: "text-ok", limited: "text-warn", incompatible: "text-bad" } as const;

export function Models() {
  const { data, refresh } = useModels();
  const [kind, setKind] = useState<Kind>("diffusion");
  const [confirm, setConfirm] = useState<CatalogModel | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [downloads, setDownloads] = useState<Record<string, Job>>({});

  // poll active downloads
  useEffect(() => {
    if (!data) return;
    const ids = Object.entries(data.downloads);
    if (!ids.length) return;
    const t = window.setInterval(async () => {
      const next: Record<string, Job> = {};
      for (const [mid, jid] of ids) next[mid] = await api.get<Job>(`/jobs/${jid}`);
      setDownloads(next);
      if (Object.values(next).some((j) => j.status !== "running" && j.status !== "queued")) {
        const failed = Object.values(next).find((j) => j.status === "failed");
        if (failed) setError(failed.error);
        refresh();
      }
    }, 1000);
    return () => window.clearInterval(t);
  }, [data]); // eslint-disable-line react-hooks/exhaustive-deps

  const installed = (data?.installed ?? []).filter((m) => m.kind === kind);
  const catalog = (data?.catalog ?? []).filter((m) => m.kind === kind && !m.installed);

  const startDownload = async (m: CatalogModel) => {
    setConfirm(null);
    setError(null);
    try {
      await api.post(`/models/${m.id}/download`, { confirm: true, allow_incompatible: m.compatibility.level === "incompatible" });
      refresh();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <>
      <PageHeader title="Models" subtitle={`Install, import and choose the models used for each task. Your GPU has ${data ? data.vram_gb.toFixed(1) : "…"} GB of video memory.`} />
      <div className="mb-6 max-w-lg">
        <Segmented value={kind} onChange={setKind} options={KINDS.map((k) => ({ value: k.value, label: k.label }))} />
      </div>
      {error && (
        <div className="mb-4">
          <Notice level="error">{error}</Notice>
        </div>
      )}

      <section>
        <h2 className="mb-3 text-lg font-semibold">Installed</h2>
        {installed.length === 0 ? (
          <p className="rounded-lg border border-dashed border-line p-5 text-sm text-muted">Nothing installed here yet. Install one from the list below or import a file you downloaded.</p>
        ) : (
          <div className="overflow-hidden rounded-lg border border-line">
            <table className="w-full text-sm">
              <thead className="bg-panel text-left text-muted">
                <tr>
                  <th className="px-4 py-2.5 font-normal">Model</th>
                  <th className="hidden px-4 py-2.5 font-normal md:table-cell">Type</th>
                  <th className="px-4 py-2.5 font-normal">Size</th>
                  <th className="hidden px-4 py-2.5 font-normal lg:table-cell">VRAM</th>
                  <th className="px-4 py-2.5 font-normal" />
                </tr>
              </thead>
              <tbody>
                {installed.map((m) => (
                  <InstalledRow key={m.id} m={m} onChange={refresh} onError={setError} loaded={data?.loaded.diffusion?.model_id === m.id || data?.loaded.networks.includes(m.id)} />
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="mt-10">
        <h2 className="mb-1 text-lg font-semibold">Available to install</h2>
        <p className="mb-4 text-sm text-muted">Downloads start only when you confirm. Files are saved to the local models folder and work offline afterwards.</p>
        <div className="grid gap-3 md:grid-cols-2 2xl:grid-cols-3">
          {catalog.map((m) => {
            const dl = downloads[m.id];
            const busy = !!data?.downloads[m.id];
            return (
              <article key={m.id} className="flex flex-col rounded-lg border border-line bg-panel p-4">
                <div className="flex items-start justify-between gap-3">
                  <h3 className="font-semibold">{m.name}</h3>
                  <span className="shrink-0 text-sm text-muted">{formatBytes(m.size_bytes)}</span>
                </div>
                <p className="mt-1.5 flex-1 text-sm text-muted">{m.description}</p>
                <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs">
                  <span className={levelCls[m.compatibility.level]}>{m.compatibility.note}</span>
                  <span className="text-faint">Licence: {m.license}</span>
                </div>
                <div className="mt-4">
                  {busy ? (
                    <div>
                      <div className="h-1.5 overflow-hidden rounded-full bg-line">
                        <div className="safelight-bar h-full" style={{ width: `${(dl?.progress ?? 0) * 100}%` }} />
                      </div>
                      <div className="mt-1.5 flex items-center justify-between text-xs text-muted">
                        <span className="truncate">{dl?.message ?? "Starting…"}</span>
                        {dl && (
                          <button className="text-bad hover:underline" onClick={() => api.post(`/jobs/${dl.id}/cancel`)}>
                            Cancel
                          </button>
                        )}
                      </div>
                    </div>
                  ) : (
                    <Button variant={m.compatibility.level === "incompatible" ? "ghost" : "primary"} onClick={() => setConfirm(m)}>
                      <Download className="h-4 w-4" /> Install
                    </Button>
                  )}
                </div>
              </article>
            );
          })}
          {catalog.length === 0 && <p className="text-sm text-muted">Every catalog model of this type is installed.</p>}
        </div>
      </section>

      <ImportSection kind={kind} inbox={data?.inbox_dir} onImported={refresh} />

      {confirm && <ConfirmDownload m={confirm} onCancel={() => setConfirm(null)} onConfirm={() => startDownload(confirm)} />}
    </>
  );
}

function InstalledRow({ m, onChange, onError, loaded }: { m: InstalledModel; onChange: () => void; onError: (e: string) => void; loaded?: boolean }) {
  const [busy, setBusy] = useState(false);
  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    try {
      await fn();
      onChange();
    } catch (e) {
      onError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <tr className="border-t border-line">
      <td className="px-4 py-3">
        <div className="flex items-center gap-2">
          <span className="font-medium">{m.name}</span>
          {m.is_default && <span className="rounded bg-safelight/15 px-1.5 text-xs text-safelight">Default</span>}
          {loaded && <span className="rounded bg-dev/15 px-1.5 text-xs text-dev">In memory</span>}
        </div>
        <div className="text-xs text-faint">
          {m.id} · {m.source === "imported" ? "imported" : "catalog"}
          {m.compatibility && <span className={cx("ml-2", levelCls[m.compatibility.level])}>{m.compatibility.note}</span>}
        </div>
      </td>
      <td className="hidden px-4 py-3 text-muted md:table-cell">
        {m.family}
        {m.scale ? ` · ${m.scale}x` : ""} · {m.format}
      </td>
      <td className="px-4 py-3 text-muted">{formatBytes(m.size_bytes)}</td>
      <td className="hidden px-4 py-3 text-muted lg:table-cell">{m.vram_min_gb != null ? `${m.vram_min_gb}–${m.vram_rec_gb} GB` : "–"}</td>
      <td className="px-4 py-3 text-right">
        <div className="flex justify-end gap-1">
          {!m.is_default && m.family !== "yunet" && (
            <Button variant="quiet" disabled={busy} onClick={() => act(() => api.post(`/models/${m.id}/default`))}>
              Make default
            </Button>
          )}
          <Button
            variant="quiet"
            disabled={busy}
            aria-label={`Remove ${m.name}`}
            onClick={() => window.confirm(`Remove ${m.name}? Its files (${formatBytes(m.size_bytes)}) are deleted from disk.`) && act(() => api.del(`/models/${m.id}`))}
          >
            <Trash2 className="h-4 w-4" />
          </Button>
        </div>
      </td>
    </tr>
  );
}

function ConfirmDownload({ m, onCancel, onConfirm }: { m: CatalogModel; onCancel: () => void; onConfirm: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => ref.current?.showModal(), []);
  return (
    <dialog ref={ref} onClose={onCancel} className="m-auto w-[min(520px,92vw)] rounded-lg border border-line bg-panel p-6 text-paper backdrop:bg-black/70">
      <h2 className="text-lg font-semibold">Install {m.name}?</h2>
      <dl className="mt-4 grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-sm">
        <dt className="text-muted">Download size</dt>
        <dd>{formatBytes(m.size_bytes)}</dd>
        <dt className="text-muted">Source</dt>
        <dd className="break-all">{m.homepage}</dd>
        <dt className="text-muted">Licence</dt>
        <dd>{m.license}</dd>
        <dt className="text-muted">Your GPU</dt>
        <dd className={levelCls[m.compatibility.level]}>{m.compatibility.note}</dd>
      </dl>
      {m.compatibility.level === "incompatible" && (
        <div className="mt-4">
          <Notice level="warn">This model will not run on your current hardware. Install it only if you plan to upgrade.</Notice>
        </div>
      )}
      <p className="mt-4 text-sm text-muted">This is the only time the app connects to the internet for this model. Only the model files are requested; no images or prompts are sent.</p>
      <div className="mt-6 flex justify-end gap-2">
        <Button onClick={() => ref.current?.close()}>Cancel</Button>
        <Button variant="primary" onClick={onConfirm}>
          <Download className="h-4 w-4" /> Download {formatBytes(m.size_bytes)}
        </Button>
      </div>
    </dialog>
  );
}

function ImportSection({ kind, inbox, onImported }: { kind: Kind; inbox?: string; onImported: () => void }) {
  const [files, setFiles] = useState<{ path: string; name: string; size_bytes: number; guess_kind: Kind }[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [msg, setMsg] = useState<{ level: "ok" | "error"; text: string } | null>(null);
  const [importKind, setImportKind] = useState<Kind>(kind);
  const [name, setName] = useState("");
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => setImportKind(kind), [kind]);
  const scan = () => api.get<{ files: typeof files }>("/models/inbox").then((r) => setFiles(r.files));
  useEffect(() => {
    scan();
  }, []);

  const done = (text: string) => {
    setMsg({ level: "ok", text });
    setName("");
    onImported();
    scan();
  };

  const uploadFile = async (f: File) => {
    setBusy(f.name);
    setMsg(null);
    const fd = new FormData();
    fd.append("file", f);
    fd.append("kind", importKind);
    if (name) fd.append("name", name);
    try {
      const r = await api.post<InstalledModel>("/models/import", fd);
      done(`Imported ${r.name} (${r.family}).`);
    } catch (e) {
      setMsg({ level: "error", text: (e as Error).message });
    } finally {
      setBusy(null);
    }
  };

  const importPath = async (p: string, k: Kind) => {
    setBusy(p);
    setMsg(null);
    try {
      const r = await api.post<InstalledModel>("/models/import-path", { path: p, kind: k, move: true });
      done(`Imported ${r.name} (${r.family}).`);
    } catch (e) {
      setMsg({ level: "error", text: (e as Error).message });
    } finally {
      setBusy(null);
    }
  };

  return (
    <section className="mt-10 rounded-lg border border-line p-5">
      <h2 className="text-lg font-semibold">Import a model file</h2>
      <p className="mt-1 max-w-[75ch] text-sm text-muted">
        Use files you downloaded yourself: Stable Diffusion checkpoints (.safetensors preferred), ESRGAN-family upscalers (.pth, .safetensors) or GFPGAN/CodeFormer weights. Files are checked
        before they are added. Large checkpoints are faster to import by copying them into the inbox folder.
      </p>
      <div className="mt-4 grid gap-3 md:grid-cols-[200px_1fr_auto]">
        <Select value={importKind} onChange={setImportKind} options={KINDS.map((k) => ({ value: k.value, label: k.label }))} />
        <input className={inputCls} placeholder="Display name (optional)" value={name} onChange={(e) => setName(e.target.value)} />
        <Button onClick={() => input.current?.click()} disabled={!!busy}>
          {busy && !busy.includes("/") ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />} Choose file
        </Button>
        <input
          ref={input}
          type="file"
          className="hidden"
          accept=".safetensors,.ckpt,.pth,.pt,.bin,.onnx"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) uploadFile(f);
            e.target.value = "";
          }}
        />
      </div>
      {msg && (
        <div className="mt-3">
          <Notice level={msg.level}>{msg.text}</Notice>
        </div>
      )}
      <div className="mt-6">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold">Inbox folder</h3>
          <Button variant="quiet" onClick={scan}>
            Rescan
          </Button>
        </div>
        <p className="text-xs text-faint">{inbox}</p>
        {files.length === 0 ? (
          <p className="mt-2 text-sm text-muted">No model files in the inbox.</p>
        ) : (
          <ul className="mt-2 divide-y divide-line rounded-md border border-line">
            {files.map((f) => (
              <li key={f.path} className="flex items-center gap-3 px-3 py-2 text-sm">
                <FolderInput className="h-4 w-4 text-muted" />
                <span className="min-w-0 flex-1 truncate">{f.name}</span>
                <span className="text-muted">{formatBytes(f.size_bytes)}</span>
                <Button variant="ghost" className="py-1" disabled={!!busy} onClick={() => importPath(f.path, f.guess_kind)}>
                  {busy === f.path ? <Loader2 className="h-4 w-4 animate-spin" /> : null} Import as {KINDS.find((k) => k.value === f.guess_kind)?.label.toLowerCase()}
                </Button>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}
