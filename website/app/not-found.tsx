import Link from "next/link";

export default function NotFound() {
  return (
    <div className="card notice">
      <h1>Nothing here</h1>
      <p>The model only covers the 50 stocks in the NIFTY 50. <Link href="/">See all 50</Link></p>
    </div>
  );
}
