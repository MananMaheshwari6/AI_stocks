"use client";

import Link from "next/link";
import { useState } from "react";
import type { Signal, StockSummary } from "@/lib/api";
import { percent, rupees, signedPercent } from "@/lib/format";
import { SignalBadge } from "./SignalBadge";

const FILTERS = ["All", "BUY", "HOLD", "SELL"] as const;

export function StockTable({ stocks }: { stocks: StockSummary[] }) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<"All" | Signal>("All");

  const words = query.trim().toLowerCase();
  const shown = stocks
    .filter((s) => filter === "All" || s.signal === filter)
    .filter((s) => `${s.symbol} ${s.name} ${s.industry}`.toLowerCase().includes(words))
    .sort((a, b) => b.confidence - a.confidence);
  const count = (f: (typeof FILTERS)[number]) =>
    f === "All" ? stocks.length : stocks.filter((s) => s.signal === f).length;

  return (
    <section>
      <div className="controls">
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search a company, e.g. Reliance"
          aria-label="Search stocks"
        />
        <div className="filters" role="group" aria-label="Filter by signal">
          {FILTERS.map((f) => (
            <button key={f} type="button" aria-pressed={filter === f} onClick={() => setFilter(f)}>
              {f} <span className="muted">{count(f)}</span>
            </button>
          ))}
        </div>
      </div>

      {shown.length === 0 ? (
        <p className="empty">No NIFTY 50 stock matches. The model only covers the 50 stocks in the index.</p>
      ) : (
        <div className="card table-wrap">
          <table>
            <thead>
              <tr>
                <th>Company</th>
                <th className="num wide-only">Close</th>
                <th className="num wide-only">Day</th>
                <th>Signal</th>
                <th className="num">Confidence</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((s) => (
                <tr key={s.symbol}>
                  <td>
                    <Link href={`/stock/${encodeURIComponent(s.symbol)}`} className="row-link">
                      <strong>{s.symbol}</strong>
                      <span className="muted company">{s.name}</span>
                    </Link>
                  </td>
                  <td className="num wide-only">{rupees(s.close)}</td>
                  <td className="num wide-only">{signedPercent(s.change)}</td>
                  <td><SignalBadge signal={s.signal} /></td>
                  <td className="num">{percent(s.confidence)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
