import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SAARTHI / AgriRoute — AI-Powered Agricultural Intelligence & Routing",
  description:
    "5-model AI/ML platform for Indian agricultural supply chains: Hybrid Semantic Retrieval, PyTorch LSTM Forecasting, 15-Zone Surplus/Deficit Engine, CropGuard Spoilage Kinetics, and Multimodal Road+Rail Route Optimization.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="bg-[#050b07] text-emerald-50 antialiased selection:bg-emerald-500/30 selection:text-emerald-200">
        {children}
      </body>
    </html>
  );
}
