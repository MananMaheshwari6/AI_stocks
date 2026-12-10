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

export type NewsView = "good" | "bad" | "unclear" | "none";
export type Decision = {
  final: Signal;
  market: Signal;
  news: NewsView;
  news_score: number | null;
  headlines: number;
  cancelled: boolean;
};
export type DecidedStock = StockSummary & { decision: Decision };

export type Sentiment = "negative" | "neutral" | "positive";
export type NewsItem = {
  id: number;
  headline: string;
  url: string;
  source: string;
  published: string;
  companies: { symbol: string; sentiment: Sentiment; certainty: number }[];
};
type NewsStatus = { updated: string | null; collected: number };

export type StockDetail = StockSummary & {
  decision: Decision | null;
  news: NewsItem[];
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

export type Decisions = Omit<Overview, "stocks"> & {
  session: string;
  locks_at: string;
  locked: boolean;
  news: NewsStatus;
  stocks: DecidedStock[];
};

type PerNewsModel = { ours: number; finbert: number; finbert_india: number };
export type DiaryDay = {
  date: string; saved_at: string; late: boolean; locked: boolean; calls: number; changed_by_news: number;
  known: number; market_right: number; final_right: number;
};

export type ModelReport = {
  news: { headlines: number; accuracy: PerNewsModel; same_day: PerNewsModel; next_day: PerNewsModel };
  combined: {
    period: [string, string]; calls: number; market_accuracy: number; final_accuracy: number;
    changed: { calls: number; market_right: number; final_right: number };
    trading: Record<"market" | "market_and_news", { return: number }>;
  };
  diary: DiaryDay[];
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
async function call<T>(path: string, init?: RequestInit): Promise<Result<T>> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch {
    return {
      status: 0,
      error: "The prediction service is not running. Start the Python backend, then reload this page.",
    };
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof body?.detail === "string" ? body.detail : "The prediction service did not accept this request.";
    return { status: response.status, error: detail };
  }
  return { data: body as T };
}

export const getOverview = () => call<Overview>("/api/stocks");
export const getDecisions = () => call<Decisions>("/api/decisions");
export const getNews = () => call<NewsStatus & { items: NewsItem[] }>("/api/news");
export const getStock = (symbol: string) => call<StockDetail>(`/api/stocks/${encodeURIComponent(symbol)}`);
export const getModelReport = () => call<ModelReport>("/api/model");

// ---------- simulator ----------
export type AccountSummary = {
  id: number;
  name: string;
  mode: "live" | "replay";
  uses: "market" | "news";
  twin: number | null;
  capital: number;
  start: string;
  created: string;
  sessions: number;
  last_session: string | null;
  summary: { value: number; profit: number; return: number; nifty_return: number; all_stocks_return: number };
};

/** symbol, shares, buy price, buy date, close, profit in rupees after buying charges */
export type Holding = [string, number, number, string, number, number];
export type Day = { date: string; value: number; cash: number; nifty: number; all_stocks: number; holdings: Holding[] };
export type Trade = {
  date: string; ticker: string; side: "BUY" | "SELL"; shares: number; price: number; fees: number;
  profit: number | null; why: string;
};
export type Account = AccountSummary & {
  days: Day[];
  trades: Trade[];
  next_orders: { side: "BUY" | "SELL"; ticker: string; why: string }[];
  rules: { max_weight: number; max_sector_weight: number; cost_per_side: number; stop_atr: number; hold_days: number };
};

export const getAccounts = () => call<{ as_of: string | null; accounts: AccountSummary[] }>("/api/simulator");
export const getAccount = (id: string) => call<Account>(`/api/simulator/${encodeURIComponent(id)}`);
export const createAccount = (body: { name: string; mode: string; capital: number; start?: string }) =>
  call<{ id: number }>("/api/simulator", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
export const createPair = (capital: number) =>
  call<{ ids: [number, number] }>("/api/simulator/pair", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ capital }),
  });
export const deleteAccount = (id: number) => call<null>(`/api/simulator/${id}`, { method: "DELETE" });
