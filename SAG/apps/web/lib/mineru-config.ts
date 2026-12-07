import type { MinerUProvider } from "./types";

export const MINERU_OFFICIAL_BASE_URL = "https://mineru.net/api/v4";

const LEGACY_302_HOSTS = new Set(["api.302.ai", "api.302ai.cn"]);

/** Normalize any legacy provider value (including retired "302") to "official". */
export function normalizeMinerUProvider(value?: unknown): MinerUProvider {
  return value === "official" ? "official" : "official";
}

function isLegacy302Url(url: string): boolean {
  try {
    return LEGACY_302_HOSTS.has(new URL(url).hostname.toLowerCase());
  } catch {
    return false;
  }
}

/**
 * Sanitize a stored or user-entered MinerU base URL so retired 302.AI endpoints
 * automatically fall back to MinerU's official v4 endpoint while custom
 * self-hosted/proxy URLs remain untouched.
 */
export function sanitizeMinerUBaseUrl(url: string | null | undefined): string {
  const trimmed = (url ?? "").trim();
  if (!trimmed) return "";
  return isLegacy302Url(trimmed) ? MINERU_OFFICIAL_BASE_URL : trimmed;
}

export function mineruProviderBaseUrl(
  current = "",
  previous: MinerUProvider | string = "official",
  next: MinerUProvider | string = "official",
): string {
  void current;
  void previous;
  const resolved = normalizeMinerUProvider(next);
  return resolved === "official" ? MINERU_OFFICIAL_BASE_URL : MINERU_OFFICIAL_BASE_URL;
}
