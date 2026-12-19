import type { ButtonHTMLAttributes, ReactNode } from "react";
import { AlertTriangle, CheckCircle2, Info, XCircle } from "lucide-react";

export function cx(...c: (string | false | null | undefined)[]) {
  return c.filter(Boolean).join(" ");
}

type Variant = "primary" | "ghost" | "danger" | "quiet";
export function Button({
  variant = "ghost",
  className,
  children,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  const styles: Record<Variant, string> = {
    primary:
      "bg-safelight text-ink font-semibold hover:bg-[#f7b863] disabled:bg-raised disabled:text-faint shadow-[0_0_24px_-6px_var(--color-safelight)] disabled:shadow-none",
    ghost: "border border-line text-paper hover:bg-raised disabled:text-faint",
    danger: "border border-bad/40 text-bad hover:bg-bad/10",
    quiet: "text-muted hover:text-paper hover:bg-raised",
  };
  return (
    <button
      className={cx(
        "inline-flex items-center justify-center gap-2 rounded-md px-3.5 py-2 text-sm transition-colors disabled:cursor-not-allowed",
        styles[variant],
        className,
      )}
      {...rest}
    >
      {children}
    </button>
  );
}

export function Field({ label, hint, children, aside }: { label: string; hint?: ReactNode; children: ReactNode; aside?: ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1.5 flex items-baseline justify-between gap-2 text-[13px] text-muted">
        <span>{label}</span>
        {aside && <span className="text-paper tabular-nums">{aside}</span>}
      </span>
      {children}
      {hint && <span className="mt-1 block text-xs text-faint">{hint}</span>}
    </label>
  );
}

export function Slider({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  format,
  hint,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step?: number;
  format?: (v: number) => string;
  hint?: ReactNode;
}) {
  return (
    <Field label={label} aside={format ? format(value) : value} hint={hint}>
      <input
        type="range"
        className="w-full"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </Field>
  );
}

export const inputCls =
  "w-full rounded-md border border-line bg-raised px-3 py-2 text-sm text-paper placeholder:text-faint focus:border-safelight/60 focus:outline-none";

export function Select<T extends string>({
  value,
  onChange,
  options,
  className,
}: {
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: string; disabled?: boolean }[];
  className?: string;
}) {
  return (
    <select className={cx(inputCls.replace("w-full ", ""), "appearance-auto", className ?? "w-full")} value={value} onChange={(e) => onChange(e.target.value as T)}>
      {options.map((o) => (
        <option key={o.value} value={o.value} disabled={o.disabled}>
          {o.label}
        </option>
      ))}
    </select>
  );
}

export function Toggle({ checked, onChange, label, hint }: { checked: boolean; onChange: (v: boolean) => void; label: ReactNode; hint?: ReactNode }) {
  return (
    <label className="flex cursor-pointer items-start gap-3">
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={cx(
          "relative mt-0.5 h-5 w-9 shrink-0 rounded-full transition-colors",
          checked ? "bg-safelight" : "bg-line",
        )}
      >
        <span className={cx("absolute top-0.5 h-4 w-4 rounded-full bg-paper transition-all", checked ? "left-[18px]" : "left-0.5")} />
      </button>
      <span className="text-sm">
        {label}
        {hint && <span className="block text-xs text-faint">{hint}</span>}
      </span>
    </label>
  );
}

export function Segmented<T extends string | number>({
  value,
  onChange,
  options,
}: {
  value: T;
  onChange: (v: T) => void;
  options: { value: T; label: ReactNode; title?: string }[];
}) {
  return (
    <div className="flex rounded-md border border-line bg-raised p-0.5" role="radiogroup">
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          title={o.title}
          onClick={() => onChange(o.value)}
          className={cx(
            "flex-1 rounded px-2 py-1.5 text-sm transition-colors",
            value === o.value ? "bg-panel text-safelight shadow-sm" : "text-muted hover:text-paper",
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Group({ title, children, actions }: { title: string; children: ReactNode; actions?: ReactNode }) {
  return (
    <section className="space-y-4 border-t border-line pt-5 first:border-t-0 first:pt-0">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-paper">{title}</h3>
        {actions}
      </div>
      {children}
    </section>
  );
}

export function Notice({ level = "info", children }: { level?: "info" | "ok" | "warn" | "error"; children: ReactNode }) {
  const map = {
    info: { Icon: Info, cls: "border-dev/30 text-dev" },
    ok: { Icon: CheckCircle2, cls: "border-ok/30 text-ok" },
    warn: { Icon: AlertTriangle, cls: "border-warn/30 text-warn" },
    error: { Icon: XCircle, cls: "border-bad/40 text-bad" },
  }[level];
  return (
    <div className={cx("flex gap-2.5 rounded-md border bg-panel px-3 py-2.5 text-sm", map.cls)} role={level === "error" ? "alert" : "status"}>
      <map.Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="text-paper/90">{children}</div>
    </div>
  );
}

export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: string; actions?: ReactNode }) {
  return (
    <header className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-[28px] font-semibold leading-tight tracking-[-0.01em]">{title}</h1>
        {subtitle && <p className="mt-1 max-w-[70ch] text-sm text-muted">{subtitle}</p>}
      </div>
      {actions}
    </header>
  );
}
