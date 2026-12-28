export function formatPercent(value: number, decimals = 2): string {
  return `${(value * 100).toFixed(decimals)}%`;
}

export function formatMetric(value: number, decimals = 4): string {
  return value.toFixed(decimals);
}

export function truncateText(text: string, maxLen = 90): string {
  if (text.length <= maxLen) return text;
  return `${text.slice(0, maxLen).trimEnd()}...`;
}
