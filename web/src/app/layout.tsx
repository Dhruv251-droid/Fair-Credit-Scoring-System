import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "FairGig CreditScore | Explainable & Fairness-Aware Gig Worker Credit Scoring",
  description:
    "Alternative credit scoring platform for Indian gig-economy workers powered by 14-criterion MCDA (LR, HGB, LGBM, GB, XGB) and Neon Postgres.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full bg-slate-950 text-slate-100 font-sans">{children}</body>
    </html>
  );
}
