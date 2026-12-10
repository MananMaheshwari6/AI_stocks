import type { Reason, Signal } from "@/lib/api";

export function ReasonBars({ reasons, signal }: { reasons: Reason[]; signal: Signal }) {
  const largest = Math.max(...reasons.map((r) => Math.abs(r.push)), 1e-9);
  return (
    <section className="card">
      <h2>What pushed the model towards or away from {signal}</h2>
      <p className="legend">
        <span><i className="swatch against" /> Against {signal}</span>
        <span><i className="swatch towards" /> Towards {signal}</span>
      </p>
      <ul className="reasons">
        {reasons.map((r) => {
          const width = `${(Math.abs(r.push) / largest) * 50}%`;
          const towards = r.push >= 0;
          return (
            <li key={r.label} title={`${r.push >= 0 ? "+" : ""}${r.push.toFixed(3)} log-odds`}>
              <span className="reason-label">
                {r.label} <span className="muted">{r.value ?? "not available"}</span>
              </span>
              <span className="diverging" role="img" aria-label={`${towards ? "towards" : "against"} ${signal}`}>
                <span
                  className={towards ? "towards" : "against"}
                  style={towards ? { left: "50%", width } : { right: "50%", width }}
                />
              </span>
            </li>
          );
        })}
      </ul>
      <p className="muted small">
        Before it looks at any input, the model leans towards BUY, the most common outcome in its training data. So it can
        answer BUY even when most bars point the other way. These are the 8 strongest of 19 inputs, measured with SHAP. They explain how the model decided, not why the price will move.
      </p>
    </section>
  );
}
