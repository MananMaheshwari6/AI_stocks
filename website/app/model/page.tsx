import type { Metadata } from "next";
import { Notice } from "@/components/Notice";
import { getModelReport } from "@/lib/api";
import { longDate, percent } from "@/lib/format";

export const metadata: Metadata = { title: "How good is it?" };

export default async function ModelPage() {
  const result = await getModelReport();
  if ("error" in result) return <Notice title="The report is not available">{result.error}</Notice>;

  const r = result.data;
  return (
    <>
      <h1>How good is the model?</h1>
      <p className="lead">
        It is a little better than guessing. It can tell when a stock is likely to make a big move, but it cannot
        reliably tell whether that move will be up or down.
      </p>
      <p className="muted">
        All numbers come from {r.calls.toLocaleString("en-IN")} predictions between {longDate(r.period[0])} and{" "}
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
    </>
  );
}
