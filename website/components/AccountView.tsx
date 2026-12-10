"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import type { Account, Trade } from "@/lib/api";
import { longDate, percent, rupees, signedPercent, signedRupees, wholeRupees } from "@/lib/format";
import { EquityChart } from "./EquityChart";

const SPEEDS = [
  { label: "Slow", ms: 1000 },
  { label: "Normal", ms: 250 },
  { label: "Fast", ms: 50 },
];
const TRADES_SHOWN = 50;

function StockLink({ symbol }: { symbol: string }) {
  return <Link href={`/stock/${encodeURIComponent(symbol)}`}>{symbol}</Link>;
}

export function AccountView({ account }: { account: Account }) {
  const { days, trades, capital, mode } = account;
  const router = useRouter();
  // null = the newest day, so a live run moves on when new data arrives
  const [chosen, setChosen] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const last = days.length - 1;
  const at = chosen === null ? last : Math.min(chosen, last);

  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(() => {
      setChosen((c) => Math.min((c ?? last) + 1, last));
    }, SPEEDS[speed].ms);
    return () => clearInterval(timer);
  }, [playing, speed, last]);
  const running = playing && at < last;

  useEffect(() => {
    if (mode !== "live") return;
    const timer = setInterval(() => router.refresh(), 60_000);
    return () => clearInterval(timer);
  }, [mode, router]);

  if (days.length === 0) {
    return (
      <div className="card notice" role="status">
        <h2>Waiting for the next market close</h2>
        <p>
          The agent reads the first closing prices on or after {longDate(account.start)}, then buys when the market next
          opens. New prices arrive after 4 pm on trading days.
        </p>
      </div>
    );
  }

  const day = days[at];
  const profit = day.value - capital;
  const past: Trade[] = trades.filter((t) => t.date <= day.date);
  const closed = past.filter((t) => t.profit !== null);
  const wins = closed.filter((t) => (t.profit ?? 0) > 0).length;
  const charges = past.reduce((sum, t) => sum + t.fees, 0);
  let peak = capital;
  let drawdown = 0;
  for (const d of days.slice(0, at + 1)) {
    peak = Math.max(peak, d.value);
    drawdown = Math.min(drawdown, d.value / peak - 1);
  }

  const play = () => {
    if (running) return setPlaying(false);
    if (at >= last) setChosen(0);
    setPlaying(true);
  };
  const moveTo = (n: number) => {
    setPlaying(false);
    setChosen(n >= last ? null : Math.max(n, 0));
  };

  return (
    <>
      <section className="card">
        <h2>{profit >= 0 ? "Profit" : "Loss"} after {at + 1} {at === 0 ? "session" : "sessions"}</h2>
        <p className={`figure ${profit >= 0 ? "gain" : "loss"}`}>
          {signedRupees(profit)} <span className="figure-side">{signedPercent(day.value / capital - 1)}</span>
        </p>
        <p>
          {wholeRupees(capital)} became <strong>{wholeRupees(day.value)}</strong> by the close of {longDate(day.date)}.
        </p>
        <dl className="facts">
          <div><dt>NIFTY 50 in that time</dt><dd>{signedPercent(day.nifty / capital - 1)}</dd></div>
          <div><dt>All 50 stocks equally</dt><dd>{signedPercent(day.all_stocks / capital - 1)}</dd></div>
          <div><dt>Sales that made a profit</dt><dd>{closed.length ? `${percent(wins / closed.length)} of ${closed.length}` : "None yet"}</dd></div>
          <div><dt>Biggest fall from a high</dt><dd>{percent(Math.abs(drawdown), 1)}</dd></div>
          <div><dt>Charges paid</dt><dd>{wholeRupees(charges)}</dd></div>
        </dl>
      </section>

      {days.length > 1 && (
        <div className="player" role="group" aria-label="Move through the days">
          <button type="button" className="primary" onClick={play}>{running ? "Pause" : at >= last ? "Play from start" : "Play"}</button>
          <button type="button" onClick={() => moveTo(at - 1)} disabled={at === 0} aria-label="Previous day">‹</button>
          <button type="button" onClick={() => moveTo(at + 1)} disabled={at >= last} aria-label="Next day">›</button>
          <input type="range" min={0} max={last} value={at} onChange={(e) => moveTo(Number(e.target.value))}
            aria-label="Day" aria-valuetext={longDate(day.date)} />
          <span className="num player-date">{longDate(day.date)}</span>
          <label className="speed">
            Speed
            <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
              {SPEEDS.map((s, i) => <option key={s.label} value={i}>{s.label}</option>)}
            </select>
          </label>
        </div>
      )}

      {days.length > 1 ? (
        <EquityChart days={days} shown={at + 1} />
      ) : (
        <p className="muted">The chart appears after the second session.</p>
      )}

      <section className="card">
        <h2>Holding now: {day.holdings.length} {day.holdings.length === 1 ? "stock" : "stocks"}, and {wholeRupees(day.cash)} in cash</h2>
        {day.holdings.length === 0 ? (
          <p className="muted">No stocks held at the close of this day.</p>
        ) : (
          <div className="scroll">
            <table>
              <thead>
                <tr><th>Stock</th><th className="num wide-only">Shares</th><th className="num wide-only">Bought at</th>
                  <th className="num">Close</th><th className="num">Profit or loss</th></tr>
              </thead>
              <tbody>
                {day.holdings.map(([symbol, shares, entry, date, close, gain]) => (
                  <tr key={symbol}>
                    <td><StockLink symbol={symbol} /> <span className="muted small wide-only">since {longDate(date)}</span></td>
                    <td className="num wide-only">{shares.toLocaleString("en-IN", { maximumFractionDigits: 2 })}</td>
                    <td className="num wide-only">{rupees(entry)}</td>
                    <td className="num">{rupees(close)}</td>
                    <td className="num">{signedRupees(gain)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {mode === "live" && at === last && (
        <section className="card">
          <h2>Orders for the next market open</h2>
          {account.next_orders.length === 0 ? (
            <p className="muted">None. The agent found nothing it is sure enough about.</p>
          ) : (
            <ul className="orders">
              {account.next_orders.map((o) => (
                <li key={`${o.side}${o.ticker}`}>
                  <strong>{o.side === "BUY" ? "Buy" : "Sell"} <StockLink symbol={o.ticker} /></strong> <span className="muted">{o.why}</span>
                </li>
              ))}
            </ul>
          )}
        </section>
      )}

      <section className="card">
        <h2>Trades so far: {past.length}</h2>
        {past.length === 0 ? (
          <p className="muted">No trades yet.</p>
        ) : (
          <>
            <div className="scroll">
              <table>
                <thead>
                  <tr><th>Date</th><th>Trade</th><th className="num wide-only">Price</th><th className="num">Profit or loss</th>
                    <th className="wide-only">Why</th></tr>
                </thead>
                <tbody>
                  {past.slice(-TRADES_SHOWN).reverse().map((t) => (
                    <tr key={`${t.date}${t.side}${t.ticker}`}>
                      <td className="num left">{t.date}</td>
                      <td>{t.side === "BUY" ? "Bought" : "Sold"} {t.shares.toLocaleString("en-IN", { maximumFractionDigits: 2 })} <StockLink symbol={t.ticker} /></td>
                      <td className="num wide-only">{rupees(t.price)}</td>
                      <td className="num">{t.profit === null ? "" : signedRupees(t.profit)}</td>
                      <td className="wide-only">{t.why}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {past.length > TRADES_SHOWN && <p className="muted small">Showing the latest {TRADES_SHOWN}.</p>}
          </>
        )}
      </section>
    </>
  );
}
