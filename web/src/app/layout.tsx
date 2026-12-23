import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "PredictX Mission Control | NASA C-MAPSS Turbofan MLOps & Digital Twin",
  description:
    "End-to-end Predictive Maintenance & MLOps platform on NASA C-MAPSS FD001 with Interactive Turbofan Digital Twin, SHAP Explainability, RUL Regression, Anomaly Detection, and HITL Maintenance.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark h-full antialiased">
      <body className="min-h-full bg-[#030712] text-slate-100 font-sans hud-grid">
        {children}
      </body>
    </html>
  );
}
