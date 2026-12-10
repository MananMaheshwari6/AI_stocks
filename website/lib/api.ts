import "server-only";

const API_URL = process.env.API_URL ?? "http://127.0.0.1:8000";

export type Signal = "BUY" | "HOLD" | "SELL";

export type StockSummary = {
  symbol: string;
  name: string;
  industry: string;
  date: string;
  close: number;
  change: number;
  signal: Signal;
  confidence: number;
  probabilities: Record<Signal, number>;
};

export type Candle = { time: string; open: number; high: number; low: number; close: number };
export type Reason = { label: string; value: string | null; push: number };

export type StockDetail = StockSummary & {
  reasons: Reason[];
  history: Candle[];
  track_record: {
    similar_confidence: { accuracy: number; calls: number };
    this_stock: { accuracy: number; calls: number; always_buy: number } | null;
  };
};

type Level = { value: number; change: number };
export type Overview = {
  as_of: string;
  refreshing: boolean;
  error: string | null;
  nifty: Level;
  vix: Level;
  stocks: StockSummary[];
};

export type ModelReport = {
  period: [string, string];
  calls: number;
  accuracy: number;
  always_buy: number;
  direction_accuracy: number;
  direction_base_rate: number;
  by_confidence: { confidence: number; accuracy: number; calls: number }[];
};

export type Result<T> = { data: T } | { error: string; status: number };

/** Never throws: pages show the reason when the prediction service is down. */
async function get<T>(path: string): Promise<Result<T>> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`);
  } catch {
    return {
      status: 0,
      error: "The prediction service is not running. Start the Python backend, then reload this page.",
    };
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    return { status: response.status, error: body?.detail ?? "The prediction service returned an error." };
  }
  return { data: body as T };
}

export const getOverview = () => get<Overview>("/api/stocks");
export const getStock = (symbol: string) => get<StockDetail>(`/api/stocks/${encodeURIComponent(symbol)}`);
export const getModelReport = () => get<ModelReport>("/api/model");
