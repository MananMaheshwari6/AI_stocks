"use client";

type Props<F extends string> = {
  query: string;
  onQuery: (text: string) => void;
  placeholder: string;
  filters: readonly { value: F; label: string; count: number }[];
  filter: F;
  onFilter: (value: F) => void;
};

/** Search box and filter buttons above a list. */
export function TableControls<F extends string>({ query, onQuery, placeholder, filters, filter, onFilter }: Props<F>) {
  return (
    <div className="controls">
      <input type="search" value={query} onChange={(e) => onQuery(e.target.value)} placeholder={placeholder} aria-label="Search" />
      <div className="filters" role="group" aria-label="Filter">
        {filters.map((f) => (
          <button key={f.value} type="button" aria-pressed={filter === f.value} onClick={() => onFilter(f.value)}>
            {f.label} <span className="muted">{f.count}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
