import { describe, expect, it } from "vitest";
import {
  formatPercentage,
  formatWilsonInterval,
  passRateFromCounts,
} from "@/ui/scoreFormatting";

describe("score formatting", () => {
  it("formats percentages and Wilson endpoints to one decimal place", () => {
    expect(formatPercentage(0.933102225349176)).toBe("93.3%");
    expect(formatWilsonInterval(0.6395811352592431, 0.9476312541037835)).toBe(
      "95% Wilson CI [64.0%, 94.8%]",
    );
  });

  it("derives the displayed pass rate from the same case counts as its interval", () => {
    const nPassed = 17;
    const nCases = 20;
    const passRate = passRateFromCounts(nPassed, nCases);
    const low = 0.6395811352592431;
    const high = 0.9476312541037835;

    expect(passRate).toBe(nPassed / nCases);
    expect(formatPercentage(passRate)).toBe("85.0%");
    expect(passRate).toBeGreaterThan(low);
    expect(passRate).toBeLessThan(high);
    expect(formatWilsonInterval(low, high)).toBe("95% Wilson CI [64.0%, 94.8%]");
  });
});
