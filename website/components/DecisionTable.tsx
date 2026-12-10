"use client";

import Link from "next/link";
import { useState } from "react";
import type { DecidedStock, Decision, NewsView, Signal } from "@/lib/api";
import { percent } from "@/lib/format";
import { SignalBadge } from "./SignalBadge";
import { TableControls } from "./TableControls";

type Filter = "All" | Signal | "Cancelled";
const FILTERS: Filter[] = ["All", "BUY", "HOLD", "SELL", "Cancelled"];

const NEWS: Record<NewsView, { text: string; className: string }> = {
  good: { text: "Good", className: "badge badge-buy" },
  bad: { text: "Bad", className: "badge badge-sell" },
  unclear: { text: "Mixed or neutral", className: "" },
  none: { text: "No news", className: "muted" },
};

export function NewsVerdict({ decision }: { decision: Decision }) {
  const { text, className } = NEWS[decision.news];
  return (
    <>
      <span className={className}>{text}</span>
      {decision.headlines > 0 && (
        <span className="muted small company">{decision.headlines} {decision.headlines === 1 ? "headline" : "headlines"}</span>
      )}
    </>
  );
}

export function DecisionTable({ stocks }: { stocks: DecidedStock[] }) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<Filter>("All");

  const matches = (s: DecidedStock, f: Filter) =>
    f === "All" || (f === "Cancelled" ? s.decision.cancelled : s.decision.final === f);
  const words = query.trim().toLowerCase();
  const shown = stocks
    .filter((s) => matches(s, filter))
    .filter((s) => `${s.symbol} ${s.name} ${s.industry}`.toLowerCase().includes(words))
    .sort((a, b) => b.confidence - a.confidence);

  return (
    <section>
      <TableControls
        query={query}
        onQuery={setQuery}
        placeholder="Search a company, e.g. Reliance"
        filters={FILTERS.map((f) => ({
          value: f,
          label: f === "Cancelled" ? "Cancelled by news" : f,
          count: stocks.filter((s) => matches(s, f)).length,
        }))}
        filter={filter}
        onFilter={setFilter}
      />
      {shown.length === 0 ? (
        <p className="empty">
          {filter === "Cancelled" && !words ? "The news has not cancelled any call." : "No NIFTY 50 stock matches."}
        </p>
      ) : (
        <div className="card table-wrap">
          <table>
            <thead>
              <tr><th>Company</th><th>Market model</th><th>News</th><th>Final</th></tr>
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
                  <td>{s.decision.market} <span className="muted num">{percent(s.confidence)}</span></td>
                  <td><NewsVerdict decision={s.decision} /></td>
                  <td>
                    <SignalBadge signal={s.decision.final} />
                    {s.decision.cancelled && <span className="muted small company">{s.decision.market} cancelled</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
