"use client";

import { ColorType, createChart, LineSeries, type IChartApi, type ISeriesApi } from "lightweight-charts";
import { useEffect, useRef, useState } from "react";
import type { Day } from "@/lib/api";
import { longDate, wholeRupees } from "@/lib/format";

const LINES = [
  { key: "value", label: "Agent", color: "--series-1" },
  { key: "nifty", label: "NIFTY 50", color: "--series-2" },
  { key: "all_stocks", label: "All 50 stocks equally", color: "--series-3" },
] as const;

/** `days` are all sessions, so the time axis stays still; only the first `shown` are drawn. */
export function EquityChart({ days, shown }: { days: Day[]; shown: number }) {
  const box = useRef<HTMLDivElement>(null);
  const chart = useRef<IChartApi | null>(null);
  const series = useRef<ISeriesApi<"Line">[]>([]);
  const [hoveredDate, setHoveredDate] = useState<string | null>(null);
  const visible = days.slice(0, shown);
  const day = visible.find((d) => d.date === hoveredDate) ?? visible[visible.length - 1];

  useEffect(() => {
    if (!box.current) return;
    const c = createChart(box.current, {
      autoSize: true,
      handleScroll: false,
      handleScale: false,
      rightPriceScale: { borderVisible: false },
      timeScale: { borderVisible: false },
      localization: { locale: "en-IN", priceFormatter: wholeRupees },
    });
    chart.current = c;
    series.current = LINES.map(() => c.addSeries(LineSeries, { lineWidth: 2, priceLineVisible: false, lastValueVisible: false }));
    c.subscribeCrosshairMove((e) => setHoveredDate((e.time as string) ?? null));

    const scheme = window.matchMedia("(prefers-color-scheme: dark)");
    const paint = () => {
      const css = getComputedStyle(document.documentElement);
      const color = (name: string) => css.getPropertyValue(name).trim();
      c.applyOptions({
        layout: { background: { type: ColorType.Solid, color: color("--surface") }, textColor: color("--muted") },
        grid: { vertLines: { visible: false }, horzLines: { color: color("--line") } },
      });
      series.current.forEach((s, i) => s.applyOptions({ color: color(LINES[i].color) }));
    };
    paint();
    scheme.addEventListener("change", paint);
    return () => {
      scheme.removeEventListener("change", paint);
      c.remove();
      chart.current = null;
    };
  }, []);

  useEffect(() => {
    series.current.forEach((s, i) =>
      s.setData(days.map((d, n) => (n < shown ? { time: d.date, value: d[LINES[i].key] } : { time: d.date }))));
    chart.current?.timeScale().setVisibleLogicalRange({ from: 0, to: days.length - 1 });
  }, [days, shown]);

  return (
    <section className="card">
      <h2>Value of the money over time</h2>
      <div>
        <p className="muted small">{longDate(day.date)}</p>
        <ul className="chart-key">
          {LINES.map((l) => (
            <li key={l.key}>
              <i style={{ background: `var(${l.color})` }} /> <strong className="num">{wholeRupees(day[l.key])}</strong> {l.label}
            </li>
          ))}
        </ul>
      </div>
      <div ref={box} className="price-chart" />
    </section>
  );
}
