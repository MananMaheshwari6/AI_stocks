"use client";

import Link from "next/link";
import { useState } from "react";
import type { NewsItem, Sentiment } from "@/lib/api";
import { dateTime, percent } from "@/lib/format";
import { TableControls } from "./TableControls";

const MOOD: Record<Sentiment, { label: string; icon: string; className: string }> = {
  positive: { label: "Positive", icon: "▲", className: "badge-buy" },
  neutral: { label: "Neutral", icon: "■", className: "badge-hold" },
  negative: { label: "Negative", icon: "▼", className: "badge-sell" },
};
const FILTERS = ["all", "positive", "neutral", "negative"] as const;
type Filter = (typeof FILTERS)[number];

/** Headlines only, for use on a stock page. */
export function Headlines({ items }: { items: NewsItem[] }) {
  return (
    <ul className="news">
      {items.map((item) => (
        <li key={item.id}>
          <a href={item.url} target="_blank" rel="noopener noreferrer">{item.headline}</a>
          <span className="muted small">{item.source}, {dateTime(item.published)}</span>
          <ul className="moods">
            {item.companies.map((c) => {
              const { label, icon, className } = MOOD[c.sentiment];
              return (
                <li key={c.symbol}>
                  <Link href={`/stock/${encodeURIComponent(c.symbol)}`}>{c.symbol}</Link>{" "}
                  <span className={`badge ${className}`}><span aria-hidden="true">{icon}</span> {label}</span>{" "}
                  <span className="muted num">{percent(Math.min(c.certainty, 0.99))}</span>
                </li>
              );
            })}
          </ul>
        </li>
      ))}
    </ul>
  );
}

export function NewsList({ items }: { items: NewsItem[] }) {
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<Filter>("all");

  const matches = (item: NewsItem, f: Filter) => f === "all" || item.companies.some((c) => c.sentiment === f);
  const words = query.trim().toLowerCase();
  const shown = items
    .filter((item) => matches(item, filter))
    .filter((item) => `${item.headline} ${item.source} ${item.companies.map((c) => c.symbol).join(" ")}`.toLowerCase().includes(words));

  return (
    <section>
      <TableControls
        query={query}
        onQuery={setQuery}
        placeholder="Search a company, word or source"
        filters={FILTERS.map((f) => ({
          value: f,
          label: f === "all" ? "All" : MOOD[f].label,
          count: items.filter((item) => matches(item, f)).length,
        }))}
        filter={filter}
        onFilter={setFilter}
      />
      {shown.length === 0 ? <p className="empty">No headline matches.</p> : <div className="card"><Headlines items={shown} /></div>}
      <p className="muted small list-note">
        The percentage is how sure the model is. On a test of 250 recent headlines it was right 86% of the time.
      </p>
    </section>
  );
}
