import type { Metadata } from "next";
import "./globals.css";
export const metadata:Metadata={title:"Touch Landscapes",description:"A field guide to seeing touch: GelSight, skin and robotics."};
export default function RootLayout({children}:Readonly<{children:React.ReactNode}>){return <html lang="en"><body>{children}</body></html>}
