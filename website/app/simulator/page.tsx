import type { Metadata } from "next";
import Link from "next/link";
import { Notice } from "@/components/Notice";
import { StartForm } from "@/components/StartForm";
import { getAccounts } from "@/lib/api";
import { longDate, signedPercent, signedRupees } from "@/lib/format";

export const metadata: Metadata = { title: "Simulator" };

export default async function SimulatorPage() {
  const result = await getAccounts();
  if ("error" in result) return <Notice title="The simulator is not available">{result.error}</Notice>;
  const { accounts, as_of } = result.data;
  if (!as_of) return <Notice title="Getting prices">The first download takes about a minute. Reload this page shortly.</Notice>;

  return (
    <>
      <h1>Let the agent trade with virtual money</h1>
      <p className="lead">
        Each day after the market closes, it reads the model&rsquo;s predictions and decides what to buy or sell at the next
        open. The prices are real, the money is not.
      </p>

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
                        {a.mode === "live" ? "Live" : "Replay"} from {longDate(a.start)}, {a.sessions} {a.sessions === 1 ? "session" : "sessions"}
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
