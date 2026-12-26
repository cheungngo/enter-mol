import React from "react";

export const metadata = {
  title: "λ EnterMol — Open Molecular Intelligence Research Platform",
  description: "Ask molecular science questions grounded in registered publications, structures, and benchmarks.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-paper text-ink">{children}</body>
    </html>
  );
}
