import type { Metadata } from "next";
import Link from "next/link";
import { AutoRefresh } from "@/components/AutoRefresh";
import { Notice } from "@/components/Notice";
import { StartForm } from "@/components/StartForm";
import { getAccounts } from "@/lib/api";
import { longDate, signedPercent, signedRupees, wholeRupees } from "@/lib/format";

export const metadata: Metadata = { title: "Simulator" };

export default async function SimulatorPage() {
  const result = await getAccounts();
  if ("error" in result) return <Notice title="The simulator is not available">{result.error}</Notice>;
  const { accounts, as_of } = result.data;
  if (!as_of) return <Notice title="Getting prices">The first download takes about a minute. Reload this page shortly.</Notice>;

  const withNews = accounts.filter((a) => a.uses === "news");
  const pairs = withNews.flatMap((news) => {
    const market = accounts.find((a) => a.id === news.twin);
    return market ? [{ news, market }] : [];
  });

  return (
    <>
      <AutoRefresh />
      <h1>Let the agent trade with virtual money</h1>
      <p className="lead">
        Each day after the market closes, it reads the model&rsquo;s predictions and decides what to buy or sell at the next
        open. The prices are real, the money is not.
      </p>

      {pairs.map(({ news, market }) => (
        <section key={news.id} className="card">
          <h2>What does the news add?</h2>
          <dl className="facts">
            <div><dt><Link href={`/simulator/${market.id}`}>Market model only</Link></dt><dd>{signedPercent(market.summary.return)}</dd></div>
            <div><dt><Link href={`/simulator/${news.id}`}>Market model + news</Link></dt><dd>{signedPercent(news.summary.return)}</dd></div>
            <div><dt>NIFTY 50</dt><dd>{signedPercent(news.summary.nifty_return)}</dd></div>
          </dl>
          <p className="muted small">
            Both started {longDate(news.start)} with {wholeRupees(news.capital)}, after {news.sessions}{" "}
            {news.sessions === 1 ? "session" : "sessions"}. Give it a few months: an early gap is mostly luck.
          </p>
        </section>
      ))}

      {accounts.length > 0 && (
        <section className="card">
          <h2>Your runs</h2>
          <div className="scroll">
            <table>
              <thead>
                <tr><th>Run</th><th className="num">Profit or loss</th><th className="num">Return</th><th className="num wide-only">NIFTY 50</th></tr>
              </thead>
              <tbody>
                {accounts.map((a) => (
                  <tr key={a.id}>
                    <td>
                      <Link href={`/simulator/${a.id}`}><strong>{a.name}</strong></Link>
                      <span className="muted company">
                        {a.mode === "live" ? "Live" : "Replay"}{a.uses === "news" ? " with news" : ""} from {longDate(a.start)}, {a.sessions} {a.sessions === 1 ? "session" : "sessions"}
                      </span>
                    </td>
                    <td className="num">{signedRupees(a.summary.profit)}</td>
                    <td className="num">{signedPercent(a.summary.return)}</td>
                    <td className="num wide-only">{signedPercent(a.summary.nifty_return)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <div className="two-columns">
        <StartForm mode="live" lastDay={as_of} />
        <StartForm mode="replay" lastDay={as_of} />
      </div>
    </>
  );
}
