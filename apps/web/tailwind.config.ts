import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        paper: "#f3eee6",
        raised: "#faf7f2",
        ink: "#1c1917",
        muted: "#57534e",
        rule: "#d6cfc4",
        accent: "#7c2d12",
        emergence: "#7e22ce"
      }
    }
  },
  plugins: []
};

export default config;
