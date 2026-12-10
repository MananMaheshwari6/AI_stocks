import type { Metadata } from "next";
import { AutoRefresh } from "@/components/AutoRefresh";
import { NewsList } from "@/components/NewsList";
import { Notice } from "@/components/Notice";
import { getNews } from "@/lib/api";
import { dateTime } from "@/lib/format";

export const metadata: Metadata = { title: "News" };

export default async function NewsPage() {
  const result = await getNews();
  if ("error" in result) return <Notice title="The news is not available">{result.error}</Notice>;

  const { items, updated, collected } = result.data;
  if (!updated) return <Notice title="Getting the news">The first collection takes about a minute. Reload this page shortly.</Notice>;
  return (
    <>
      <AutoRefresh />
      <h1>Latest news on NIFTY 50 companies</h1>
      <p className="lead">
        Our news model reads each headline and judges whether it is good or bad for the company it names. One headline
        can be good for one company and bad for another.
      </p>
      <p className="muted">
        Last checked {dateTime(updated)}. {items.length} of the {collected.toLocaleString("en-IN")} headlines collected
        so far name a NIFTY 50 company{items.length >= 200 ? " (showing the newest 200)" : ""}.
      </p>
      <NewsList items={items} />
    </>
  );
}
