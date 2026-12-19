import { NavLink, Outlet } from "react-router-dom";
import { Boxes, Brush, Gauge, History, Maximize2, Settings, Sparkles, Wand2 } from "lucide-react";
import { useGpu } from "../lib/hooks";
import { cx } from "./ui";

const NAV = [
  { to: "/", label: "Dashboard", Icon: Gauge, end: true },
  { to: "/generate", label: "Generate", Icon: Sparkles },
  { to: "/upscale", label: "Upscale", Icon: Maximize2 },
  { to: "/enhance", label: "Enhance", Icon: Wand2 },
  { to: "/editor", label: "Image editor", Icon: Brush },
  { to: "/models", label: "Models", Icon: Boxes },
  { to: "/history", label: "Library", Icon: History },
  { to: "/settings", label: "Settings", Icon: Settings },
];

export function Layout() {
  return (
    <div className="flex h-full">
      <aside className="flex w-[64px] shrink-0 flex-col border-r border-line bg-panel lg:w-[212px]">
        <div className="flex h-16 items-center gap-2.5 px-4">
          <svg viewBox="0 0 32 32" className="h-7 w-7 shrink-0" aria-hidden>
            <circle cx="16" cy="16" r="11" fill="none" stroke="var(--color-safelight)" strokeWidth="3" />
            <circle cx="16" cy="16" r="3.5" fill="var(--color-safelight)" />
          </svg>
          <span className="hidden text-[15px] font-semibold tracking-tight lg:block">Image Studio</span>
        </div>
        <nav className="flex flex-1 flex-col gap-0.5 px-2 py-2" aria-label="Main">
          {NAV.map(({ to, label, Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              title={label}
              className={({ isActive }) =>
                cx(
                  "flex items-center gap-3 rounded-md px-3 py-2 text-sm transition-colors",
                  isActive ? "bg-raised text-paper" : "text-muted hover:bg-raised/60 hover:text-paper",
                )
              }
            >
              {({ isActive }) => (
                <>
                  <Icon className={cx("h-[18px] w-[18px] shrink-0", isActive && "text-safelight")} />
                  <span className="hidden lg:block">{label}</span>
                </>
              )}
            </NavLink>
          ))}
        </nav>
        <GpuBadge />
      </aside>
      <main className="scroll-thin flex-1 overflow-y-auto">
        <div className="mx-auto max-w-[1500px] px-5 py-7 lg:px-8">
          <Outlet />
        </div>
      </main>
    </div>
  );
}

function GpuBadge() {
  const { data } = useGpu(3000);
  if (!data) return null;
  const pct = data.memory_used_pct ?? 0;
  return (
    <div className="hidden border-t border-line px-4 py-3 text-xs lg:block" title="GPU memory in use">
      <div className="mb-1.5 flex justify-between text-muted">
        <span className="truncate">{data.available ? data.name?.replace("NVIDIA GeForce ", "") : "CPU only"}</span>
        {data.temperature_c != null && <span>{data.temperature_c}°C</span>}
      </div>
      {data.available && (
        <>
          <div className="h-1.5 overflow-hidden rounded-full bg-line">
            <div className="h-full rounded-full bg-dev transition-all" style={{ width: `${pct}%` }} />
          </div>
          <div className="mt-1.5 flex justify-between text-faint">
            <span>
              {((data.memory_used_mb ?? 0) / 1024).toFixed(1)} / {((data.memory_total_mb ?? 0) / 1024).toFixed(1)} GB
            </span>
            <span>{data.current_job ? "Working" : "Idle"}</span>
          </div>
        </>
      )}
    </div>
  );
}
