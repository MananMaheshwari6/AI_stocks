import type { Signal } from "@/lib/api";
import { percent } from "@/lib/format";

const MEANING: Record<Signal, string> = {
  BUY: "rises 2% first",
  HOLD: "stays within 2%",
  SELL: "falls 2% first",
};

export function ProbabilityBars({ probabilities }: { probabilities: Record<Signal, number> }) {
  return (
    <dl className="bars">
      {(["BUY", "HOLD", "SELL"] as const).map((name) => (
        <div key={name} className="bar-row">
          <dt>{name} <span className="muted">{MEANING[name]}</span></dt>
          <dd>
            <span className="track"><span className="fill" style={{ width: percent(probabilities[name], 1) }} /></span>
            <span className="num">{percent(probabilities[name])}</span>
          </dd>
        </div>
      ))}
    </dl>
  );
}
