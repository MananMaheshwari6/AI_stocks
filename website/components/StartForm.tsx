"use client";

import { useActionState } from "react";
import { startAccount } from "@/app/simulator/actions";

export function StartForm({ mode, lastDay }: { mode: "live" | "replay"; lastDay: string }) {
  const [state, action, pending] = useActionState(startAccount, null);
  const live = mode === "live";
  return (
    <form action={action} className="card">
      <h2>{live ? "Start a live run" : "Replay the past"}</h2>
      <p>
        {live
          ? "Trades from today onwards and carries on by itself. The comparison starts two runs with the same money and rules, where only one of them uses the news."
          : "See what the agent would have done since the date you choose, day by day."}
      </p>
      <input type="hidden" name="mode" value={mode} />
      {live && (
        <label>
          Type
          <select name="uses" defaultValue="both">
            <option value="both">Compare with and without news</option>
            <option value="market">Market model only</option>
          </select>
        </label>
      )}
      <label>{live ? "Name (for a single run)" : "Name"}<input name="name" maxLength={60} defaultValue={live ? "Live run" : "Replay"} required /></label>
      <label>
        Virtual money (₹)
        <input name="capital" type="number" min={10000} max={1000000000} step={1000} defaultValue={live ? 100000 : 1000000} required />
      </label>
      {!live && (
        <label>Start date<input name="start" type="date" min="2024-01-01" max={lastDay} defaultValue="2024-01-01" required /></label>
      )}
      {state && <p className="form-error" role="alert">{state.error}</p>}
      <button type="submit" className="primary" disabled={pending}>
        {pending ? "Starting…" : live ? "Start live run" : "Start replay"}
      </button>
    </form>
  );
}
