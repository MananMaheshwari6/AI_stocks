import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { AutoRefresh } from "@/components/AutoRefresh";
import { AccountView } from "@/components/AccountView";
import { DeleteButton } from "@/components/DeleteButton";
import { Notice } from "@/components/Notice";
import { getAccount } from "@/lib/api";
import { longDate, percent } from "@/lib/format";

export const metadata: Metadata = { title: "Simulator run" };

export default async function RunPage({ params }: PageProps<"/simulator/[id]">) {
  const result = await getAccount((await params).id);
  if ("error" in result) {
    if (result.status === 404 || result.status === 422) notFound();
    return <Notice title="This run is not available">{result.error}</Notice>;
  }
  const account = result.data;
  const { rules } = account;
  return (
    <>
      <Link href="/simulator" className="back">← All runs</Link>
      <div>
        <h1>{account.name}</h1>
        <p className="muted">
          {account.mode === "live"
            ? `Live since ${longDate(account.start)}. It updates by itself after 4 pm on trading days.`
            : `Replay from ${longDate(account.start)}`}
        </p>
      </div>
      {account.mode === "live" && <AutoRefresh />}
      <AccountView account={account} />
      <section className="card">
        <h2>How the agent trades</h2>
        <ul className="plain">
          {account.uses === "news" && (
            <li>It follows the final prediction. Clearly bad news cancels a BUY and clearly good news cancels a SELL, so the waiting orders can change until the market opens.</li>
          )}
          <li>It buys when the model says BUY and rates a rise clearly more likely than a fall.</li>
          <li>It puts at most {percent(rules.max_weight)} of the money in one stock and {percent(rules.max_sector_weight)} in one sector. Jumpy stocks get less.</li>
          <li>It sells when the model says SELL, when the price falls {rules.stop_atr} typical daily ranges, or after {rules.hold_days} sessions unless the model still says BUY.</li>
          <li>Every trade costs {percent(rules.cost_per_side, 2)} for taxes, charges and slippage.</li>
          <li>Dividends count as reinvested. The NIFTY 50 figure leaves them out, which favours the agent by roughly 1% a year.</li>
          {account.mode === "replay" && (
            <li>&ldquo;All 50 stocks equally&rdquo; is the fairer comparison in a replay: today&rsquo;s NIFTY 50 stocks are past winners, so any strategy using them looks good.</li>
          )}
        </ul>
        <DeleteButton id={account.id} name={account.name} />
      </section>
    </>
  );
}
