import Link from "next/link";

export default function NotFound() {
  return (
    <div className="card notice">
      <h1>Page not found</h1>
      <p>The stock must be in the NIFTY 50, and deleted simulator runs are gone for good. <Link href="/">See all 50 stocks</Link></p>
    </div>
  );
}
