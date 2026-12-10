"use client";

import { AreaSeries, ColorType, createChart } from "lightweight-charts";
import { useEffect, useRef, useState } from "react";
import type { Candle } from "@/lib/api";
import { longDate, rupees } from "@/lib/format";

export function PriceChart({ history }: { history: Candle[] }) {
  const box = useRef<HTMLDivElement>(null);
  const last = history[history.length - 1];
  const [hovered, setHovered] = useState<Candle | null>(null);
  const shown = hovered ?? last;

  useEffect(() => {
    const element = box.current;
    if (!element) return;
    const byDate = new Map(history.map((c) => [c.time, c]));
    const chart = createChart(element, {
      autoSize: true,
      handleScroll: false,
      handleScale: false,
      rightPriceScale: { borderVisible: false },
      timeScale: { borderVisible: false },
      localization: { locale: "en-IN" },
    });
    const series = chart.addSeries(AreaSeries, { lineWidth: 2, priceLineVisible: false });
    series.setData(history.map((c) => ({ time: c.time, value: c.close })));
    chart.timeScale().fitContent();
    chart.subscribeCrosshairMove((e) => setHovered(byDate.get(e.time as string) ?? null));

    const scheme = window.matchMedia("(prefers-color-scheme: dark)");
    const paint = () => {
      const css = getComputedStyle(document.documentElement);
      const color = (name: string) => css.getPropertyValue(name).trim();
      const line = color("--series-1");
      chart.applyOptions({
        layout: { background: { type: ColorType.Solid, color: color("--surface") }, textColor: color("--muted") },
        grid: { vertLines: { visible: false }, horzLines: { color: color("--line") } },
      });
      series.applyOptions({ lineColor: line, topColor: `${line}1a`, bottomColor: `${line}1a` });
    };
    paint();
    scheme.addEventListener("change", paint);
    return () => {
      scheme.removeEventListener("change", paint);
      chart.remove();
    };
  }, [history]);

  return (
    <section className="card">
      <h2>Closing price, last {history.length} sessions</h2>
      <p className="muted">
        {longDate(shown.time)}: <span className="strong">{rupees(shown.close)}</span>
        <span className="wide-only"> (low {rupees(shown.low)}, high {rupees(shown.high)})</span>
      </p>
      <div ref={box} className="price-chart" />
      <p className="muted small">Prices are adjusted for dividends and share splits.</p>
    </section>
  );
}
