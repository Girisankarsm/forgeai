export function passRateFromCounts(nPassed: number, nCases: number): number {
  return nCases > 0 ? nPassed / nCases : 0;
}

export function formatPercentage(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function formatWilsonInterval(low: number, high: number): string {
  return `95% Wilson CI [${formatPercentage(low)}, ${formatPercentage(high)}]`;
}
