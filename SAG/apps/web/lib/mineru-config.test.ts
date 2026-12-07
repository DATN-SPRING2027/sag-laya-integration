import { describe, expect, it } from "vitest";

import {
  MINERU_OFFICIAL_BASE_URL,
  mineruProviderBaseUrl,
  normalizeMinerUProvider,
  sanitizeMinerUBaseUrl,
} from "./mineru-config";

describe("mineru-config (official-only normalization)", () => {
  it("always resolves mineruProviderBaseUrl to the official MinerU v4 endpoint with no 302 trap", () => {
    expect(MINERU_OFFICIAL_BASE_URL).toBe("https://mineru.net/api/v4");
    expect(mineruProviderBaseUrl("", "official", "official")).toBe(
      "https://mineru.net/api/v4",
    );
    expect(
      mineruProviderBaseUrl(
        "https://api.302ai.cn",
        "302" as unknown as "official",
        "302" as unknown as "official",
      ),
    ).toBe("https://mineru.net/api/v4");
    expect(
      mineruProviderBaseUrl(
        "https://api.302.ai",
        "official",
        "302" as unknown as "official",
      ),
    ).toBe("https://mineru.net/api/v4");
  });

  it("normalizes legacy 302 and unknown provider values to official", () => {
    expect(normalizeMinerUProvider("302")).toBe("official");
    expect(normalizeMinerUProvider("official")).toBe("official");
    expect(normalizeMinerUProvider(null)).toBe("official");
    expect(normalizeMinerUProvider(undefined)).toBe("official");
  });

  it("replaces legacy 302.ai base URLs while preserving custom official endpoints", () => {
    expect(sanitizeMinerUBaseUrl("https://api.302ai.cn")).toBe(
      "https://mineru.net/api/v4",
    );
    expect(sanitizeMinerUBaseUrl("https://api.302.ai/mineru")).toBe(
      "https://mineru.net/api/v4",
    );
    expect(sanitizeMinerUBaseUrl("https://mineru.internal.corp/api/v4")).toBe(
      "https://mineru.internal.corp/api/v4",
    );
    expect(sanitizeMinerUBaseUrl("")).toBe("");
    expect(sanitizeMinerUBaseUrl(null)).toBe("");
  });
});
