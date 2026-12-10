import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { NewsVerdict } from "@/components/DecisionTable";
import { Headlines } from "@/components/NewsList";
import { Notice } from "@/components/Notice";
import { PriceChart } from "@/components/PriceChart";
import { ProbabilityBars } from "@/components/ProbabilityBars";
import { ReasonBars } from "@/components/ReasonBars";
import { SignalBadge } from "@/components/SignalBadge";
import { getStock } from "@/lib/api";
import { longDate, percent, rupees, signedPercent } from "@/lib/format";

export async function generateMetadata({ params }: PageProps<"/stock/[symbol]">): Promise<Metadata> {
  return { title: decodeURIComponent((await params).symbol) };
}

export default async function StockPage({ params }: PageProps<"/stock/[symbol]">) {
  const result = await getStock(decodeURIComponent((await params).symbol));
  if ("error" in result) {
    if (result.status === 404) notFound();
    return <Notice title="This prediction is not available">{result.error}</Notice>;
  }

  const stock = result.data;
  const { similar_confidence: similar, this_stock: own } = stock.track_record;
  return (
    <>
      <Link href="/" className="back">← All stocks</Link>
      <div className="stock-head">
        <div>
          <h1>{stock.name}</h1>
          <p className="muted">{stock.symbol} · {stock.industry}</p>
        </div>
        <p className="price">{rupees(stock.close)} <span className="muted">{signedPercent(stock.change)}</span></p>
      </div>

      {stock.decision && (
        <section className="card">
          <h2>Final prediction for the next 5 trading days</h2>
          <p className="verdict"><SignalBadge signal={stock.decision.final} large /></p>
          <dl className="facts">
            <div><dt>Market model</dt><dd>{stock.decision.market}</dd></div>
            <div><dt>News</dt><dd><NewsVerdict decision={stock.decision} /></dd></div>
          </dl>
          <p>
            {stock.decision.cancelled
              ? `The news points the other way, so the ${stock.decision.market} was cancelled.`
              : stock.decision.news === "none"
                ? "No news about this company since the last market open, so the market model decides alone."
                : "The news gave no reason to cancel the market model\u2019s call."}
          </p>
        </section>
      )}

      <div className="two-columns">
        <section className="card">
          <h2>What the market model says</h2>
          <p className="verdict">
            <SignalBadge signal={stock.signal} large /> <span>{percent(stock.confidence)} confidence</span>
          </p>
          <ProbabilityBars probabilities={stock.probabilities} />
          <p className="muted small">Made after the close on {longDate(stock.date)}.</p>
        </section>

        <section className="card">
          <h2>Should you trust it?</h2>
          <p>
            Past predictions with this much confidence were right{" "}
            <strong>{percent(similar.accuracy)}</strong> of the time ({similar.calls.toLocaleString("en-IN")} predictions).
          </p>
          {own && (
            <p>
              For {stock.symbol}, the model was right <strong>{percent(own.accuracy)}</strong> of the time.
              Always answering BUY would have been right {percent(own.always_buy)}.
            </p>
          )}
          <p className="muted small">
            Measured from January 2024 to September 2026, on data the model was not trained on.{" "}
            <Link href="/model">How good is the model?</Link>
          </p>
        </section>
      </div>

      <section className="card">
        <h2>Latest news</h2>
        {stock.news.length ? <Headlines items={stock.news} /> : <p className="muted">No headlines about {stock.symbol} collected yet.</p>}
      </section>

      <PriceChart history={stock.history} />
      <ReasonBars reasons={stock.reasons} signal={stock.signal} />
    </>
  );
}
