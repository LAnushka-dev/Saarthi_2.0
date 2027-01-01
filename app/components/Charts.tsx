"use client";

import React from "react";

export function ForecastChart({
  history,
  targetYear,
  predicted,
  lower,
  upper,
  unit = "kMT",
}: {
  history: { year: number; production_mt: number }[];
  targetYear: number;
  predicted: number;
  lower: number;
  upper: number;
  unit?: string;
}) {
  const w = 640;
  const h = 250;
  const pad = { top: 24, right: 32, bottom: 36, left: 60 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  const allPoints = [...history.map((p) => ({ year: p.year, val: p.production_mt })), { year: targetYear, val: predicted }];
  const vals = [...history.map((p) => p.production_mt), lower, upper];
  const minVal = Math.min(...vals) * 0.94;
  const maxVal = Math.max(...vals) * 1.05;
  const years = allPoints.map((p) => p.year);
  const minYear = Math.min(...years);
  const maxYear = Math.max(...years);

  const x = (yr: number) => pad.left + ((yr - minYear) / Math.max(1, maxYear - minYear)) * innerW;
  const y = (v: number) => pad.top + innerH - ((v - minVal) / Math.max(1, maxVal - minVal)) * innerH;

  const histPath = history.map((p, i) => `${i === 0 ? "M" : "L"} ${x(p.year).toFixed(1)} ${y(p.production_mt).toFixed(1)}`).join(" ");
  const lastHist = history[history.length - 1];
  const forecastLine = lastHist
    ? `M ${x(lastHist.year).toFixed(1)} ${y(lastHist.production_mt).toFixed(1)} L ${x(targetYear).toFixed(1)} ${y(predicted).toFixed(1)}`
    : "";

  const ciPolygon = lastHist
    ? `${x(lastHist.year).toFixed(1)},${y(lastHist.production_mt).toFixed(1)} ${x(targetYear).toFixed(1)},${y(upper).toFixed(1)} ${x(targetYear).toFixed(1)},${y(lower).toFixed(1)}`
    : "";

  const yTicks = 4;
  const tickVals = Array.from({ length: yTicks + 1 }, (_, i) => minVal + ((maxVal - minVal) * i) / yTicks);

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
      <defs>
        <linearGradient id="histArea" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#10b981" stopOpacity="0.28" />
          <stop offset="100%" stopColor="#10b981" stopOpacity="0" />
        </linearGradient>
      </defs>

      {tickVals.map((tv, i) => (
        <g key={i}>
          <line x1={pad.left} x2={w - pad.right} y1={y(tv)} y2={y(tv)} stroke="rgba(148,163,184,0.12)" strokeDasharray="3 4" />
          <text x={pad.left - 8} y={y(tv) + 4} textAnchor="end" fill="#94a3b8" fontSize="10" className="mono">
            {Math.round(tv).toLocaleString()}
          </text>
        </g>
      ))}

      {/* Area fill under actuals */}
      {history.length > 1 && (
        <path
          d={`${histPath} L ${x(lastHist.year).toFixed(1)} ${(pad.top + innerH).toFixed(1)} L ${x(history[0].year).toFixed(1)} ${(pad.top + innerH).toFixed(1)} Z`}
          fill="url(#histArea)"
        />
      )}

      {/* 80% CI fan */}
      {ciPolygon && <polygon points={ciPolygon} fill="rgba(56, 189, 248, 0.2)" stroke="rgba(56, 189, 248, 0.45)" strokeWidth="1" strokeDasharray="3 2" />}

      {/* Actuals line */}
      <path d={histPath} fill="none" stroke="#10b981" strokeWidth="2.5" strokeLinejoin="round" />

      {/* Forecast dashed segment */}
      {forecastLine && <path d={forecastLine} fill="none" stroke="#38bdf8" strokeWidth="2.5" strokeDasharray="6 4" />}

      {/* Historical dots */}
      {history.map((p) => (
        <g key={p.year}>
          <circle cx={x(p.year)} cy={y(p.production_mt)} r="3.5" fill="#050b07" stroke="#34d399" strokeWidth="2" />
          <text x={x(p.year)} y={h - 12} textAnchor="middle" fill="#94a3b8" fontSize="10" className="mono">
            {p.year}
          </text>
        </g>
      ))}

      {/* Forecast dot + error whisker */}
      <line x1={x(targetYear)} x2={x(targetYear)} y1={y(lower)} y2={y(upper)} stroke="#38bdf8" strokeWidth="2" opacity="0.8" />
      <line x1={x(targetYear) - 6} x2={x(targetYear) + 6} y1={y(upper)} y2={y(upper)} stroke="#38bdf8" strokeWidth="2" />
      <line x1={x(targetYear) - 6} x2={x(targetYear) + 6} y1={y(lower)} y2={y(lower)} stroke="#38bdf8" strokeWidth="2" />
      <circle cx={x(targetYear)} cy={y(predicted)} r="5.5" fill="#38bdf8" stroke="#050b07" strokeWidth="2" />
      <text x={x(targetYear)} y={y(upper) - 8} textAnchor="middle" fill="#7dd3fc" fontSize="10" fontWeight="700" className="mono">
        {Math.round(predicted).toLocaleString()} {unit}
      </text>
      <text x={x(targetYear)} y={h - 12} textAnchor="middle" fill="#38bdf8" fontSize="10" fontWeight="700" className="mono">
        {targetYear}*
      </text>
    </svg>
  );
}

export function LossCurveChart({ lossCurve }: { lossCurve: number[] }) {
  if (!lossCurve.length) {
    return (
      <div className="flex h-36 items-center justify-center rounded-xl border border-emerald-500/10 text-xs text-slate-400">
        Linear trend fallback active (no neural training epochs)
      </div>
    );
  }
  const w = 360;
  const h = 140;
  const pad = { top: 14, right: 16, bottom: 26, left: 42 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;
  const maxL = Math.max(...lossCurve, 0.01);
  const minL = 0;

  const x = (i: number) => pad.left + (i / Math.max(1, lossCurve.length - 1)) * innerW;
  const y = (v: number) => pad.top + innerH - ((v - minL) / Math.max(1e-6, maxL - minL)) * innerH;
  const path = lossCurve.map((v, i) => `${i === 0 ? "M" : "L"} ${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
      {[0, maxL * 0.5, maxL].map((lv, i) => (
        <g key={i}>
          <line x1={pad.left} x2={w - pad.right} y1={y(lv)} y2={y(lv)} stroke="rgba(148,163,184,0.12)" strokeDasharray="2 3" />
          <text x={pad.left - 6} y={y(lv) + 3} textAnchor="end" fill="#94a3b8" fontSize="9" className="mono">
            {lv.toFixed(2)}
          </text>
        </g>
      ))}
      <path d={path} fill="none" stroke="#f59e0b" strokeWidth="2.2" />
      <circle cx={x(lossCurve.length - 1)} cy={y(lossCurve[lossCurve.length - 1])} r="3.5" fill="#f59e0b" />
      <text x={w / 2} y={h - 6} textAnchor="middle" fill="#94a3b8" fontSize="9" className="mono">
        Training Epochs (Huber Loss → {lossCurve[lossCurve.length - 1].toFixed(4)})
      </text>
    </svg>
  );
}

export function SensitivityChart({
  data,
}: {
  data: { rainfall_pct: number; rainfall_mm: number; predicted_mt: number }[];
}) {
  if (!data.length) return null;
  const maxVal = Math.max(...data.map((d) => d.predicted_mt)) * 1.05;
  const minVal = Math.min(...data.map((d) => d.predicted_mt)) * 0.85;
  return (
    <div className="flex items-end gap-2 h-32 pt-4">
      {data.map((d) => {
        const pct = Math.max(18, Math.round(((d.predicted_mt - minVal) / Math.max(1, maxVal - minVal)) * 100));
        const active = d.rainfall_pct === 0;
        return (
          <div key={d.rainfall_pct} className="flex-1 flex flex-col items-center gap-1.5 h-full justify-end">
            <span className="text-[10px] mono text-emerald-200/80">{Math.round(d.predicted_mt).toLocaleString()}</span>
            <div
              className={`w-full rounded-t-md transition-all duration-300 ${
                active
                  ? "bg-gradient-to-t from-emerald-600 to-emerald-400"
                  : d.rainfall_pct < 0
                  ? "bg-gradient-to-t from-amber-700/80 to-amber-400/90"
                  : "bg-gradient-to-t from-sky-700/80 to-sky-400/90"
              }`}
              style={{ height: `${pct}%` }}
            />
            <span className="text-[10px] mono text-slate-400">
              {d.rainfall_pct > 0 ? `+${d.rainfall_pct}%` : `${d.rainfall_pct}%`}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function DecayCurveChart({
  curve,
  transitHours,
}: {
  curve: { hours: number; ambient_loss_pct: number; cold_chain_loss_pct: number }[];
  transitHours: number;
}) {
  if (!curve.length) return null;
  const w = 620;
  const h = 230;
  const pad = { top: 20, right: 24, bottom: 34, left: 48 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;
  const maxH = Math.max(...curve.map((c) => c.hours), 1);

  const x = (hr: number) => pad.left + (hr / maxH) * innerW;
  const y = (pct: number) => pad.top + innerH - (Math.min(100, pct) / 100) * innerH;

  const ambPath = curve.map((c, i) => `${i === 0 ? "M" : "L"} ${x(c.hours).toFixed(1)} ${y(c.ambient_loss_pct).toFixed(1)}`).join(" ");
  const coldPath = curve.map((c, i) => `${i === 0 ? "M" : "L"} ${x(c.hours).toFixed(1)} ${y(c.cold_chain_loss_pct).toFixed(1)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
      {[0, 25, 50, 75, 100].map((v) => (
        <g key={v}>
          <line x1={pad.left} x2={w - pad.right} y1={y(v)} y2={y(v)} stroke="rgba(148,163,184,0.12)" strokeDasharray="3 4" />
          <text x={pad.left - 8} y={y(v) + 4} textAnchor="end" fill="#94a3b8" fontSize="10" className="mono">
            {v}%
          </text>
        </g>
      ))}
      {/* Safe 10% threshold line */}
      <line x1={pad.left} x2={w - pad.right} y1={y(10)} y2={y(10)} stroke="rgba(251,191,36,0.55)" strokeDasharray="5 4" strokeWidth="1.2" />
      <text x={w - pad.right - 2} y={y(10) - 4} textAnchor="end" fill="#fbbf24" fontSize="9" className="mono">
        10% safe threshold
      </text>

      {/* Current trip marker */}
      <line x1={x(Math.min(maxH, transitHours))} x2={x(Math.min(maxH, transitHours))} y1={pad.top} y2={pad.top + innerH} stroke="rgba(255,255,255,0.28)" strokeDasharray="4 4" />
      <text x={x(Math.min(maxH, transitHours))} y={pad.top - 6} textAnchor="middle" fill="#e2e8f0" fontSize="9" className="mono">
        Trip: {transitHours}h
      </text>

      <path d={ambPath} fill="none" stroke="#f87171" strokeWidth="2.5" />
      <path d={coldPath} fill="none" stroke="#34d399" strokeWidth="2.5" />

      {curve.filter((_, i) => i % 2 === 0 || i === curve.length - 1).map((c) => (
        <text key={c.hours} x={x(c.hours)} y={h - 10} textAnchor="middle" fill="#94a3b8" fontSize="10" className="mono">
          {c.hours}h
        </text>
      ))}
    </svg>
  );
}
