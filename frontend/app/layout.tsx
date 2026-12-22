import "./globals.css";
import type { Metadata } from "next";
import { ProjectProvider } from "@/lib/store";
import Sidebar from "@/components/Sidebar";

export const metadata: Metadata = {
  title: "NeuroEYE",
  description: "Neurohistology image analysis: H&E, IHC and fluorescence",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <ProjectProvider>
          <div className="shell">
            <Sidebar />
            <main className="main">{children}</main>
          </div>
        </ProjectProvider>
      </body>
    </html>
  );
}
