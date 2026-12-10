import type { Metadata } from "next";
import { Geist } from "next/font/google";
import Link from "next/link";
import "./globals.css";

const geist = Geist({ variable: "--font", subsets: ["latin"] });

export const metadata: Metadata = {
  title: { default: "NIFTY 50 predictions", template: "%s | NIFTY 50 predictions" },
  description: "Five-day BUY, HOLD and SELL predictions for NIFTY 50 stocks from prices and news.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={geist.variable}>
      <body>
        <header className="site-header">
          <Link href="/" className="brand">NIFTY 50 predictions</Link>
          <nav><Link href="/">Final prediction</Link><Link href="/market">Market model</Link><Link href="/news">News</Link><Link href="/simulator">Simulator</Link><Link href="/model">How good is it?</Link></nav>
        </header>
        <main>{children}</main>
        <footer>A student project for learning. Not investment advice.</footer>
      </body>
    </html>
  );
}
