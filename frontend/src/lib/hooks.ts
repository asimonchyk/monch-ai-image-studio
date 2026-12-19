import { useCallback, useEffect, useRef, useState } from "react";
import { api, type GpuInfo, type Job, type ModelsResponse } from "./api";

/** Polls a job until it reaches a terminal state. */
export function useJob(jobId: string | null, onDone?: (job: Job) => void) {
  const [job, setJob] = useState<Job | null>(null);
  const doneRef = useRef(onDone);
  doneRef.current = onDone;

  useEffect(() => {
    if (!jobId) {
      setJob(null);
      return;
    }
    let stop = false;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const j = await api.get<Job>(`/jobs/${jobId}`);
        if (stop) return;
        setJob(j);
        if (["completed", "failed", "cancelled"].includes(j.status)) {
          doneRef.current?.(j);
          return;
        }
      } catch {
        /* backend restarting - keep polling */
      }
      timer = window.setTimeout(tick, 700);
    };
    tick();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [jobId]);

  const cancel = useCallback(async () => {
    if (jobId) await api.post(`/jobs/${jobId}/cancel`);
  }, [jobId]);

  const active = !!job && (job.status === "queued" || job.status === "running");
  return { job, cancel, active };
}

export function usePoll<T>(path: string | null, intervalMs: number) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [nonce, setNonce] = useState(0);
  useEffect(() => {
    if (!path) return;
    let stop = false;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const d = await api.get<T>(path);
        if (!stop) {
          setData(d);
          setError(null);
        }
      } catch (e) {
        if (!stop) setError((e as Error).message);
      }
      if (!stop && intervalMs > 0) timer = window.setTimeout(tick, intervalMs);
    };
    tick();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [path, intervalMs, nonce]);
  return { data, error, refresh: () => setNonce((n) => n + 1) };
}

export const useGpu = (interval = 2000) => usePoll<GpuInfo>("/system/gpu", interval);
export const useModels = (interval = 0) => usePoll<ModelsResponse>("/models", interval);

/** Persist form state per page across navigation. */
export function useStoredState<T>(key: string, initial: T) {
  const [v, setV] = useState<T>(() => {
    try {
      const raw = localStorage.getItem(`studio:${key}`);
      return raw ? { ...initial, ...JSON.parse(raw) } : initial;
    } catch {
      return initial;
    }
  });
  useEffect(() => {
    localStorage.setItem(`studio:${key}`, JSON.stringify(v));
  }, [key, v]);
  return [v, setV] as const;
}
