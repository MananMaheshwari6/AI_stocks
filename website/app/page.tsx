import Link from "next/link";
import { AutoRefresh } from "@/components/AutoRefresh";
import { DecisionTable } from "@/components/DecisionTable";
import { Notice } from "@/components/Notice";
import { getDecisions } from "@/lib/api";
import { dateTime, longDate, signedPercent } from "@/lib/format";

export default async function Home() {
  const result = await getDecisions();
  if ("error" in result) return <Notice title="Predictions are not available">{result.error}</Notice>;

  const { session, locks_at, locked, news, nifty, stocks, refreshing, error } = result.data;
  return (
    <>
      <AutoRefresh />
      <h1>Final prediction for the next 5 trading days</h1>
      <p className="lead">
        The <Link href="/market">market model</Link> makes the call, then the <Link href="/news">news</Link> is used as a
        safety check. Clearly bad news cancels a BUY, and clearly good news cancels a SELL. A cancelled call becomes HOLD.
      </p>
      <dl className="facts">
        <div><dt>Based on the close of</dt><dd>{longDate(session)}</dd></div>
        <div><dt>{locked ? "Final since" : "News can change it until"}</dt><dd>{dateTime(locks_at)}</dd></div>
        <div><dt>News last checked</dt><dd>{news.updated ? dateTime(news.updated) : "Not yet"}</dd></div>
        <div><dt>NIFTY 50</dt><dd>{nifty.value.toLocaleString("en-IN")} <span className="muted">{signedPercent(nifty.change)}</span></dd></div>
      </dl>
      {refreshing && <p className="muted" role="status">Downloading newer prices. Reload in a minute.</p>}
      {error && <p className="muted" role="status">The last price update failed, so these may be out of date.</p>}
      <p className="muted">
        This is an experiment. On past data, the news check did not make the calls more accurate.{" "}
        <Link href="/model">See the results</Link>
      </p>
      <DecisionTable stocks={stocks} />
    </>
  );
}
