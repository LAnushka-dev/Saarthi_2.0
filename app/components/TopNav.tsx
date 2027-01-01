"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { getHealth, HealthResponse, ML_API_URL } from "../lib/mlApi";

export default function TopNav({ compact = false }: { compact?: boolean }) {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [offline, setOffline] = useState(false);

  useEffect(() => {
    let active = true;
    const check = () => {
      getHealth()
        .then((res) => {
          if (active) {
            setHealth(res);
            setOffline(false);
          }
        })
        .catch(() => {
          if (active) {
            setHealth(null);
            setOffline(true);
          }
        });
    };
    check();
    const id = setInterval(check, 20000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, []);

  const links = [
    { href: "/", label: "India Map" },
    { href: "/ml", label: "AI/ML Workbench" },
    { href: "/ml?tab=routing", label: "Route Optimizer" },
    { href: "/chat", label: "Connect Chat" },
  ];

  return (
    <header
      className={`sticky top-0 z-40 w-full border-b border-emerald-500/15 bg-[#050b07]/90 backdrop-blur-md ${
        compact ? "h-14" : "h-16"
      }`}
    >
      <div className="mx-auto flex h-full max-w-[1600px] items-center justify-between gap-4 px-4 sm:px-6">
        <Link href="/" className="flex items-center gap-3 group shrink-0">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-slate-50 p-1 shadow-lg shadow-emerald-950/50 overflow-hidden">
            <img src="/saarthi_logo.png" alt="SAARTHI Logo" className="h-full w-full object-contain" />
          </div>
          <div className="leading-tight">
            <div className="flex items-center gap-2">
              <span className="font-bold tracking-tight text-white group-hover:text-emerald-300 transition">
                SAARTHI
              </span>
              <span className="hidden sm:inline-block rounded-full border border-emerald-400/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-emerald-300">
                AgriRoute AI
              </span>
            </div>
            <p className="hidden md:block text-[11px] text-emerald-200/60">
              5-Model Supply-Chain Intelligence
            </p>
          </div>
        </Link>

        <nav className="hidden md:flex items-center gap-1 rounded-xl border border-emerald-500/15 bg-black/40 p-1">
          {links.map((item) => {
            const isActive =
              item.href === "/"
                ? pathname === "/"
                : item.href === "/ml"
                ? pathname === "/ml"
                : pathname.startsWith(item.href.split("?")[0]) && item.href !== "/ml?tab=routing";
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  isActive
                    ? "bg-emerald-500/20 text-emerald-200 border border-emerald-400/30"
                    : "text-emerald-100/65 hover:text-white hover:bg-white/5 border border-transparent"
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        <div className="flex items-center gap-2.5 shrink-0">
          <a
            href={`${ML_API_URL}/docs`}
            target="_blank"
            rel="noreferrer"
            className="hidden sm:inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/20 bg-emerald-950/50 px-2.5 py-1.5 text-[11px] font-medium text-emerald-200/80 hover:border-emerald-400/40 hover:text-white transition"
          >
            <span className="mono">API</span>
            <span className="opacity-60">↗</span>
          </a>

          <div
            className={`flex items-center gap-2 rounded-full border px-3 py-1 text-[11px] font-medium ${
              health
                ? "border-emerald-400/30 bg-emerald-500/10 text-emerald-300"
                : offline
                ? "border-amber-400/30 bg-amber-500/10 text-amber-300"
                : "border-white/10 bg-white/5 text-gray-300"
            }`}
            title={health ? `Backend: ${health.retrieval_backend} | ${health.forecast_engine}` : "Checking ML API..."}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                health ? "bg-emerald-400 animate-pulse" : offline ? "bg-amber-400" : "bg-gray-400"
              }`}
            />
            <span className="hidden sm:inline">
              {health ? "5 Models Live" : offline ? "API Offline" : "Connecting..."}
            </span>
          </div>
        </div>
      </div>
    </header>
  );
}
