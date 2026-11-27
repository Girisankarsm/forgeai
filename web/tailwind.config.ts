import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    colors: {
      paper: "#F1EFE8",
      surface: "#FBFAF6",
      ink: "#111111",
      "ink-soft": "#4A463F",
      ember: "#FF4F00",
      "ember-text": "#C23B00",
      white: "#FFFFFF",
      black: "#000000",
      transparent: "transparent",
    },
    fontFamily: {
      display: ['"Bricolage Grotesque"', "sans-serif"],
      mono: ['"JetBrains Mono"', "monospace"],
    },
    fontSize: {
      "10": ["10px", { lineHeight: "1.2", letterSpacing: "0.05em" }],
      "11": ["13px", { lineHeight: "1.4", letterSpacing: "0.02em" }],
      "12": ["14px", { lineHeight: "1.4" }],
      "13": ["15px", { lineHeight: "1.5" }],
      "14": ["16px", { lineHeight: "1.6" }],
      "16": ["16px", { lineHeight: "1.6" }],
      "18": ["18px", { lineHeight: "1.4" }],
      "20": ["20px", { lineHeight: "1.3" }],
      "24": ["24px", { lineHeight: "1.2" }],
      "28": ["28px", { lineHeight: "1.2" }],
      "32": ["32px", { lineHeight: "1.1" }],
      "64": ["64px", { lineHeight: "0.95", letterSpacing: "-0.03em" }],
      "84": ["84px", { lineHeight: "0.95", letterSpacing: "-0.03em" }],
      "240": ["240px", { lineHeight: "0.9", letterSpacing: "-0.03em" }],
    },
    borderRadius: {
      DEFAULT: "0",
      none: "0",
    },
    boxShadow: {
      hard: "4px 4px 0 #111111",
      none: "none",
    },
    extend: {
      spacing: Object.fromEntries(
        Array.from({ length: 21 }, (_, i) => [i, `${i * 8}px`])
      ),
      backgroundImage: {
        hatch:
          "repeating-linear-gradient(45deg, #F1EFE8, #F1EFE8 5px, #E7E4DA 5px, #E7E4DA 10px)",
      },
      transitionDuration: {
        fast: "120ms",
      },
      transitionTimingFunction: {
        step: "steps(1)",
      },
    },
  },
  plugins: [],
};

export default config;
