"use client";

import Link from "next/link";
import { useState } from "react";
import type { Signal, StockSummary } from "@/lib/api";
import { percent, rupees, signedPercent } from "@/lib/format";
import { SignalBadge } from "./SignalBadge";
import { TableControls } from "./TableControls";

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
      <TableControls
        query={query}
        onQuery={setQuery}
        placeholder="Search a company, e.g. Reliance"
        filters={FILTERS.map((f) => ({ value: f, label: f, count: count(f) }))}
        filter={filter}
        onFilter={setFilter}
      />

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
