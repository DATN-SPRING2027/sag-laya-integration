import { afterEach, describe, expect, it } from "vitest";

import {
  formatBytes,
  formatDate,
  formatTokenCount,
  resolveDefaultTimeZone,
} from "./format";

describe("format utilities (dynamic timezone & locale safety)", () => {
  const originalTzEnv = process.env.NEXT_PUBLIC_DEFAULT_TIME_ZONE;

  afterEach(() => {
    if (originalTzEnv === undefined) {
      delete process.env.NEXT_PUBLIC_DEFAULT_TIME_ZONE;
    } else {
      process.env.NEXT_PUBLIC_DEFAULT_TIME_ZONE = originalTzEnv;
    }
  });

  it("resolves default timezone from env override or runtime Intl instead of hardcoding Asia/Shanghai", () => {
    process.env.NEXT_PUBLIC_DEFAULT_TIME_ZONE = "Asia/Ho_Chi_Minh";
    expect(resolveDefaultTimeZone()).toBe("Asia/Ho_Chi_Minh");

    process.env.NEXT_PUBLIC_DEFAULT_TIME_ZONE = "Invalid/Timezone";
    const resolved = resolveDefaultTimeZone();
    expect(resolved.length).toBeGreaterThan(0);
    expect(() =>
      new Intl.DateTimeFormat("en-US", { timeZone: resolved }),
    ).not.toThrow();
  });

  it("respects explicit locale and timezone arguments cleanly", () => {
    const formatted = formatDate(
      "2026-06-15T10:00:00Z",
      "UTC",
      { dateStyle: "medium", timeStyle: "short" },
      "en-US",
    );
    expect(formatted).toContain("2026");
    expect(formatted).toContain("10:00");
    expect(formatBytes(2048, "en-US")).toBe("2 KB");
    expect(formatTokenCount(1500, "en-US")).toBe("1.5K");
  });
});
