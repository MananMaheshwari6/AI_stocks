import type { Signal } from "@/lib/api";

const ICON: Record<Signal, string> = { BUY: "▲", HOLD: "■", SELL: "▼" };

export function SignalBadge({ signal, large = false }: { signal: Signal; large?: boolean }) {
  return (
    <span className={`badge badge-${signal.toLowerCase()}${large ? " badge-large" : ""}`}>
      <span aria-hidden="true">{ICON[signal]}</span> {signal}
    </span>
  );
}
