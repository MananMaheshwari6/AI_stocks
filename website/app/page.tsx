import { Notice } from "@/components/Notice";
import { StockTable } from "@/components/StockTable";
import { getOverview } from "@/lib/api";
import { longDate, signedPercent } from "@/lib/format";

export default async function Home() {
  const result = await getOverview();
  if ("error" in result) return <Notice title="Predictions are not available">{result.error}</Notice>;

  const { as_of, nifty, vix, stocks, refreshing, error } = result.data;
  return (
    <>
      <h1>Where could each stock go in the next 5 trading days?</h1>
      <p className="lead">
        BUY means the model thinks a 2% rise is the most likely first move. SELL means a 2% fall, and HOLD means neither.
        With three answers, pure guessing gives 33% confidence.
      </p>
      <dl className="facts">
        <div><dt>Based on the close of</dt><dd>{longDate(as_of)}</dd></div>
        <div><dt>NIFTY 50</dt><dd>{nifty.value.toLocaleString("en-IN")} <span className="muted">{signedPercent(nifty.change)}</span></dd></div>
        <div><dt>India VIX</dt><dd>{vix.value} <span className="muted">{signedPercent(vix.change)}</span></dd></div>
      </dl>
      {refreshing && <p className="muted" role="status">Downloading newer prices. Reload in a minute.</p>}
      {error && <p className="muted" role="status">The last price update failed, so these may be out of date.</p>}
      <StockTable stocks={stocks} />
    </>
  );
}
