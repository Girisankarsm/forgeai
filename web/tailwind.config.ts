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
      "10": ["0.714286rem", { lineHeight: "1.2", letterSpacing: "0.05em" }],
      "11": ["0.785714rem", { lineHeight: "1.4", letterSpacing: "0.02em" }],
      "12": ["0.857143rem", { lineHeight: "1.4" }],
      "13": ["0.928571rem", { lineHeight: "1.5" }],
      "14": ["1rem", { lineHeight: "1.6" }],
      "16": ["1.142857rem", { lineHeight: "1.6" }],
      "18": ["1.285714rem", { lineHeight: "1.4" }],
      "20": ["1.428571rem", { lineHeight: "1.3" }],
      "24": ["1.714286rem", { lineHeight: "1.2" }],
      "28": ["2rem", { lineHeight: "1.2" }],
      "32": ["2.285714rem", { lineHeight: "1.1" }],
      "64": ["4.571429rem", { lineHeight: "0.95", letterSpacing: "-0.03em" }],
      "84": ["6rem", { lineHeight: "0.95", letterSpacing: "-0.03em" }],
      "240": ["17.142857rem", { lineHeight: "0.9", letterSpacing: "-0.03em" }],
    },
    borderRadius: {
      DEFAULT: "0",
      none: "0",
      full: "0",
    },
    boxShadow: {
      hard: "0.285714rem 0.285714rem 0 var(--ink)",
      none: "none",
    },
    extend: {
      spacing: Object.fromEntries(
        Array.from({ length: 21 }, (_, i) => [i, `${(i * 8) / 14}rem`])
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
