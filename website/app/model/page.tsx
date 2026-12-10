import type { Metadata } from "next";
import { Notice } from "@/components/Notice";
import { getModelReport, type ModelReport } from "@/lib/api";
import { dateTime, longDate, percent, signedPercent } from "@/lib/format";

export const metadata: Metadata = { title: "How good is it?" };

type PerModel = ModelReport["news"]["accuracy"];
function NewsCells({ values, show }: { values: PerModel; show: (x: number) => string }) {
  return (
    <>
      <td className="num"><strong>{show(values.ours)}</strong></td>
      <td className="num">{show(values.finbert)}</td>
      <td className="num">{show(values.finbert_india)}</td>
    </>
  );
}

export default async function ModelPage() {
  const result = await getModelReport();
  if ("error" in result) return <Notice title="The report is not available">{result.error}</Notice>;

  const r = result.data;
  return (
    <>
      <h1>How good are the predictions?</h1>
      <p className="lead">
        The market model is a little better than guessing. It can tell when a stock is likely to make a big move, but it cannot
        reliably tell whether that move will be up or down.
      </p>
      <p className="muted">
        These market model numbers come from {r.calls.toLocaleString("en-IN")} predictions between {longDate(r.period[0])} and{" "}
        {longDate(r.period[1])}, which the model never saw in training.
      </p>

      <div className="two-columns">
        <section className="card">
          <h2>Right answer out of three</h2>
          <p className="figure">{percent(r.accuracy, 1)}</p>
          <p>Always answering BUY gets {percent(r.always_buy, 1)}.</p>
        </section>
        <section className="card">
          <h2>Right direction, when the price did move</h2>
          <p className="figure">{percent(r.direction_accuracy, 1)}</p>
          <p>Always answering &ldquo;up&rdquo; gets {percent(r.direction_base_rate, 1)}. That gap is too small to count as skill.</p>
        </section>
      </div>

      <section className="card">
        <h2>Share of predictions that were right, by confidence</h2>
        <p>The confidence is honest: predictions made with more confidence are right more often.</p>
        <table>
          <thead><tr><th className="num">Average confidence</th><th>Right</th><th className="num">Predictions</th></tr></thead>
          <tbody>
            {r.by_confidence.map((b) => (
              <tr key={b.confidence}>
                <td className="num">{percent(b.confidence)}</td>
                <td className="bar-cell">
                  <span className="track"><span className="fill" style={{ width: percent(b.accuracy, 1) }} /></span>
                  <span className="num">{percent(b.accuracy)}</span>
                </td>
                <td className="num">{b.calls.toLocaleString("en-IN")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="card">
        <h2>Does our news model read headlines better than FinBERT?</h2>
        <p>Yes. FinBERT is the usual model for financial news. But no model&rsquo;s reading tells us what the price does the next day.</p>
        <div className="scroll">
          <table>
            <thead><tr><th>Test</th><th className="num">Ours</th><th className="num">FinBERT</th><th className="num">FinBERT-India</th></tr></thead>
            <tbody>
              <tr><td>Right on {r.news.headlines} recent headlines</td><NewsCells values={r.news.accuracy} show={(x) => percent(x)} /></tr>
              <tr><td>Agreement with the price that day</td><NewsCells values={r.news.same_day} show={(x) => x.toFixed(2)} /></tr>
              <tr><td>Agreement with the price the next day</td><NewsCells values={r.news.next_day} show={(x) => x.toFixed(2)} /></tr>
            </tbody>
          </table>
        </div>
        <p className="muted small">Agreement is a rank correlation: 0 means no link and 1 means a perfect one. The recent headlines were labelled by an AI assistant, not by people.</p>
      </section>

      <section className="card">
        <h2>Does checking the news improve the final prediction?</h2>
        <p>
          Not on past data. Between {longDate(r.combined.period[0])} and {longDate(r.combined.period[1])}, the market model
          alone was right {percent(r.combined.market_accuracy, 1)} of the time, and {percent(r.combined.final_accuracy, 1)}{" "}
          with the news check. The news changed {r.combined.changed.calls.toLocaleString("en-IN")} of{" "}
          {r.combined.calls.toLocaleString("en-IN")} calls.
        </p>
        <p>
          The trading agent ended at {signedPercent(r.combined.trading.market.return)} without news and{" "}
          {signedPercent(r.combined.trading.market_and_news.return)} with it. The old headlines have no time of day, so the
          live test below is the fairer one.
        </p>
      </section>

      <section className="card">
        <h2>Prediction diary</h2>
        <p>Every day&rsquo;s predictions are saved before the market opens and marked 5 sessions later.</p>
        {r.diary.length === 0 ? <p className="muted">The first day has not been saved yet.</p> : (
          <div className="scroll">
            <table>
              <thead>
                <tr><th>After the close of</th><th>Saved</th><th className="num">Changed by news</th>
                  <th className="num">Market model right</th><th className="num">Final right</th></tr>
              </thead>
              <tbody>
                {r.diary.map((d) => (
                  <tr key={d.date}>
                    <td>{longDate(d.date)}</td>
                    <td>{dateTime(d.saved_at)}{d.late ? " (late)" : d.locked ? "" : " (can still change)"}</td>
                    <td className="num">{d.changed_by_news} of {d.calls}</td>
                    <td className="num">{d.known ? `${d.market_right} of ${d.known}` : "Not known yet"}</td>
                    <td className="num">{d.known ? `${d.final_right} of ${d.known}` : "Not known yet"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="muted small">&ldquo;Late&rdquo; means the laptop was off before the market opened, so that day does not prove anything in advance.</p>
      </section>
    </>
  );
}
