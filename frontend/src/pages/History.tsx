import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { CheckSquare, Download, Search, Star, Trash2, X } from "lucide-react";
import { api, downloadUrl, formatBytes, imageUrl, KIND_LABEL, thumbUrl, type ImageDetail, type ImageRec } from "../lib/api";
import { Button, cx, inputCls, PageHeader, Select } from "../components/ui";

const KINDS = ["generate", "img2img", "variation", "inpaint", "outpaint", "upscale", "enhance", "upload"];
const PAGE = 60;

export function HistoryPage() {
  const [params, setParams] = useSearchParams();
  const [q, setQ] = useState("");
  const [kinds, setKinds] = useState<string[]>([]);
  const [fav, setFav] = useState(false);
  const [model, setModel] = useState("");
  const [sort, setSort] = useState("newest");
  const [items, setItems] = useState<ImageRec[]>([]);
  const [total, setTotal] = useState(0);
  const [models, setModels] = useState<string[]>([]);
  const [selecting, setSelecting] = useState(false);
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const openId = params.get("open");

  const load = useCallback(
    async (offset = 0) => {
      const sp = new URLSearchParams({ limit: String(PAGE), offset: String(offset), sort });
      if (q) sp.set("q", q);
      if (kinds.length) sp.set("kind", kinds.join(","));
      if (fav) sp.set("favorite", "true");
      if (model) sp.set("model", model);
      const r = await api.get<{ items: ImageRec[]; total: number; models: string[] }>(`/history?${sp}`);
      setItems((prev) => (offset ? [...prev, ...r.items] : r.items));
      setTotal(r.total);
      setModels(r.models);
    },
    [q, kinds, fav, model, sort],
  );

  useEffect(() => {
    const t = window.setTimeout(() => load(0), 200);
    return () => window.clearTimeout(t);
  }, [load]);

  const toggleKind = (k: string) => setKinds((ks) => (ks.includes(k) ? ks.filter((x) => x !== k) : [...ks, k]));
  const togglePick = (id: string) =>
    setPicked((s) => {
      const n = new Set(s);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });

  const exportPicked = async () => {
    const res = await fetch("/api/history/export", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ids: [...picked] }) });
    if (!res.ok) return alert("Export failed.");
    const blob = await res.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = res.headers.get("content-disposition")?.match(/filename="?([^"]+)"?/)?.[1] ?? "export.zip";
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const deletePicked = async () => {
    if (!window.confirm(`Delete ${picked.size} image(s) from disk? This cannot be undone.`)) return;
    for (const id of picked) await api.del(`/history/${id}`);
    setPicked(new Set());
    load(0);
  };

  return (
    <>
      <PageHeader
        title="Library"
        subtitle={`${total} image${total === 1 ? "" : "s"} stored locally, with the settings used to make each one.`}
        actions={
          <Button variant={selecting ? "primary" : "ghost"} onClick={() => (setSelecting(!selecting), setPicked(new Set()))}>
            <CheckSquare className="h-4 w-4" /> {selecting ? "Done selecting" : "Select"}
          </Button>
        }
      />
      <div className="mb-4 flex flex-wrap items-center gap-3">
        <div className="relative min-w-[260px] flex-1">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-faint" />
          <input className={`${inputCls} pl-9`} placeholder="Search prompts, file names, models" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search library" />
        </div>
        <Select value={model} onChange={setModel} className="w-auto" options={[{ value: "", label: "All models" }, ...models.map((m) => ({ value: m, label: m }))]} />
        <Select
          value={sort}
          onChange={setSort}
          className="w-auto"
          options={[
            { value: "newest", label: "Newest first" },
            { value: "oldest", label: "Oldest first" },
            { value: "largest", label: "Largest first" },
          ]}
        />
        <Button variant={fav ? "primary" : "ghost"} onClick={() => setFav(!fav)} aria-pressed={fav}>
          <Star className="h-4 w-4" /> Favorites
        </Button>
      </div>
      <div className="mb-5 flex flex-wrap gap-1.5">
        {KINDS.map((k) => (
          <button
            key={k}
            onClick={() => toggleKind(k)}
            aria-pressed={kinds.includes(k)}
            className={cx("rounded-full border px-3 py-1 text-xs", kinds.includes(k) ? "border-safelight text-safelight" : "border-line text-muted hover:text-paper")}
          >
            {KIND_LABEL[k]}
          </button>
        ))}
      </div>

      {selecting && (
        <div className="sticky top-0 z-10 mb-4 flex items-center gap-3 rounded-md border border-line bg-panel px-4 py-2 text-sm">
          <span>{picked.size} selected</span>
          <Button variant="quiet" onClick={() => setPicked(new Set(items.map((i) => i.id)))}>
            Select all shown
          </Button>
          <span className="flex-1" />
          <Button disabled={!picked.size} onClick={exportPicked}>
            <Download className="h-4 w-4" /> Export ZIP
          </Button>
          <Button variant="danger" disabled={!picked.size} onClick={deletePicked}>
            <Trash2 className="h-4 w-4" /> Delete
          </Button>
        </div>
      )}

      {items.length === 0 ? (
        <p className="rounded-lg border border-dashed border-line p-8 text-center text-sm text-muted">No images match these filters.</p>
      ) : (
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6">
          {items.map((img) => (
            <button
              key={img.id}
              onClick={() => (selecting ? togglePick(img.id) : setParams({ open: img.id }))}
              className={cx("group relative overflow-hidden rounded-md border-2 text-left", picked.has(img.id) ? "border-safelight" : "border-transparent hover:border-line")}
            >
              <img src={thumbUrl(img.id)} alt={img.prompt ?? img.original_name ?? ""} className="aspect-square w-full bg-panel object-cover" loading="lazy" />
              <div className="absolute inset-x-0 bottom-0 flex items-center gap-1.5 bg-gradient-to-t from-ink via-ink/70 to-transparent px-2 pb-1.5 pt-6 text-[11px] text-paper/90">
                <span>{KIND_LABEL[img.kind] ?? img.kind}</span>
                <span className="text-paper/60">
                  {img.width}×{img.height}
                </span>
                {img.favorite && <Star className="ml-auto h-3 w-3 fill-safelight text-safelight" />}
              </div>
            </button>
          ))}
        </div>
      )}
      {items.length < total && (
        <div className="mt-6 text-center">
          <Button onClick={() => load(items.length)}>Load more</Button>
        </div>
      )}
      {openId && (
        <Detail
          id={openId}
          onClose={() => setParams({})}
          onChanged={() => load(0)}
          onOpen={(id) => setParams({ open: id })}
        />
      )}
    </>
  );
}

function Detail({ id, onClose, onChanged, onOpen }: { id: string; onClose: () => void; onChanged: () => void; onOpen: (id: string) => void }) {
  const [d, setD] = useState<ImageDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setD(null);
    api.get<ImageDetail>(`/images/${id}`).then(setD).catch((e) => setError(e.message));
  }, [id]);
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);

  const toggleFav = async () => {
    if (!d) return;
    await api.patch(`/history/${d.id}`, { favorite: !d.favorite });
    setD({ ...d, favorite: !d.favorite });
    onChanged();
  };
  const remove = async () => {
    if (!d || !window.confirm("Delete this image from disk? This cannot be undone.")) return;
    await api.del(`/history/${d.id}`);
    onChanged();
    onClose();
  };

  const params = d?.params ? Object.entries(d.params).filter(([, v]) => v !== null && typeof v !== "object") : [];

  return (
    <div className="fixed inset-0 z-30 flex bg-black/75" role="dialog" aria-modal="true" aria-label="Image details" onClick={onClose}>
      <div className="lighttable flex flex-1 items-center justify-center p-6" onClick={(e) => e.stopPropagation()}>
        {d && <img src={imageUrl(d.id)} alt={d.prompt ?? ""} className="max-h-full max-w-full object-contain" />}
        {error && <p className="text-bad">{error}</p>}
      </div>
      <aside className="scroll-thin w-[380px] shrink-0 overflow-y-auto border-l border-line bg-panel p-5" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between">
          <h2 className="font-semibold">{d ? KIND_LABEL[d.kind] ?? d.kind : "…"}</h2>
          <Button variant="quiet" aria-label="Close" onClick={onClose}>
            <X className="h-4 w-4" />
          </Button>
        </div>
        {d && (
          <div className="mt-4 space-y-5 text-sm">
            <div className="text-muted">
              {d.width} × {d.height} · {formatBytes(d.file_size)} · {new Date(d.created_at * 1000).toLocaleString()}
            </div>
            <div className="flex flex-wrap gap-2">
              <a href={downloadUrl(d.id)} className="inline-flex items-center gap-2 rounded-md border border-line px-3 py-1.5 hover:bg-raised">
                <Download className="h-4 w-4" /> Download
              </a>
              {d.kind === "upload" && (
                <a href={`/api/images/${d.id}/file?download=1&original=1`} className="inline-flex items-center gap-2 rounded-md border border-line px-3 py-1.5 hover:bg-raised">
                  Original file
                </a>
              )}
              <Button className="py-1.5" onClick={toggleFav}>
                <Star className={cx("h-4 w-4", d.favorite && "fill-safelight text-safelight")} /> {d.favorite ? "Favorited" : "Favorite"}
              </Button>
              <Button variant="danger" className="py-1.5" onClick={remove}>
                <Trash2 className="h-4 w-4" /> Delete
              </Button>
            </div>
            <div className="flex flex-wrap gap-x-4 gap-y-1">
              <Link className="text-safelight hover:underline" to={`/upscale?image=${d.id}`}>
                Upscale
              </Link>
              <Link className="text-safelight hover:underline" to={`/enhance?image=${d.id}`}>
                Enhance
              </Link>
              <Link className="text-safelight hover:underline" to={`/editor?image=${d.id}`}>
                Edit
              </Link>
            </div>
            {d.prompt && (
              <div>
                <div className="mb-1 text-muted">Prompt</div>
                <p className="whitespace-pre-wrap leading-relaxed">{d.prompt}</p>
                <button className="mt-1 text-xs text-muted hover:text-paper" onClick={() => navigator.clipboard.writeText(d.prompt ?? "")}>
                  Copy prompt
                </button>
              </div>
            )}
            {d.negative_prompt && (
              <div>
                <div className="mb-1 text-muted">Negative prompt</div>
                <p className="text-paper/80">{d.negative_prompt}</p>
              </div>
            )}
            <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5">
              {d.model && (
                <>
                  <dt className="text-muted">Model</dt>
                  <dd>{d.model}</dd>
                </>
              )}
              {d.seed != null && (
                <>
                  <dt className="text-muted">Seed</dt>
                  <dd>{d.seed}</dd>
                </>
              )}
              {d.original_name && (
                <>
                  <dt className="text-muted">File</dt>
                  <dd className="truncate">{d.original_name}</dd>
                </>
              )}
              {params.map(([k, v]) => (
                <div key={k} className="contents">
                  <dt className="text-muted">{k.replace(/_/g, " ")}</dt>
                  <dd>{String(v)}</dd>
                </div>
              ))}
            </dl>
            {(d.ancestors.length > 0 || d.children.length > 0) && (
              <div>
                <div className="mb-2 text-muted">Versions</div>
                <div className="flex flex-wrap gap-2">
                  {[...d.ancestors].reverse().map((a) => (
                    <Version key={a.id} img={a} onOpen={onOpen} />
                  ))}
                  <div className="rounded border-2 border-safelight">
                    <img src={thumbUrl(d.id)} alt="This image" className="h-16 w-16 object-cover" />
                  </div>
                  {d.children.map((c) => (
                    <Version key={c.id} img={c} onOpen={onOpen} />
                  ))}
                </div>
                <p className="mt-1.5 text-xs text-faint">Originals on the left, derived versions on the right.</p>
              </div>
            )}
          </div>
        )}
      </aside>
    </div>
  );
}

function Version({ img, onOpen }: { img: ImageRec; onOpen: (id: string) => void }) {
  return (
    <button onClick={() => onOpen(img.id)} className="overflow-hidden rounded border-2 border-transparent hover:border-line" title={`${KIND_LABEL[img.kind]} ${img.width}×${img.height}`}>
      <img src={thumbUrl(img.id)} alt="" className="h-16 w-16 object-cover" />
    </button>
  );
}
