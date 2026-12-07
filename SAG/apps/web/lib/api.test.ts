import { afterEach, describe, expect, it, vi } from "vitest";

import { api, resolveApiBase, resolveRequestTimeoutMs } from "./api";

describe("api client configuration & configurable timeouts", () => {
  const originalSagApiUrl = process.env.NEXT_PUBLIC_SAG_API_URL;
  const originalApiBase = process.env.NEXT_PUBLIC_API_BASE;
  const originalReqTimeout = process.env.NEXT_PUBLIC_SAG_REQUEST_TIMEOUT_MS;
  const originalLongTimeout = process.env.NEXT_PUBLIC_SAG_LONG_REQUEST_TIMEOUT_MS;

  afterEach(() => {
    vi.restoreAllMocks();
    if (originalSagApiUrl === undefined) delete process.env.NEXT_PUBLIC_SAG_API_URL;
    else process.env.NEXT_PUBLIC_SAG_API_URL = originalSagApiUrl;
    if (originalApiBase === undefined) delete process.env.NEXT_PUBLIC_API_BASE;
    else process.env.NEXT_PUBLIC_API_BASE = originalApiBase;
    if (originalReqTimeout === undefined) delete process.env.NEXT_PUBLIC_SAG_REQUEST_TIMEOUT_MS;
    else process.env.NEXT_PUBLIC_SAG_REQUEST_TIMEOUT_MS = originalReqTimeout;
    if (originalLongTimeout === undefined) delete process.env.NEXT_PUBLIC_SAG_LONG_REQUEST_TIMEOUT_MS;
    else process.env.NEXT_PUBLIC_SAG_LONG_REQUEST_TIMEOUT_MS = originalLongTimeout;
  });

  it("prefers NEXT_PUBLIC_SAG_API_URL over NEXT_PUBLIC_API_BASE in server/test env", () => {
    process.env.NEXT_PUBLIC_SAG_API_URL = "http://127.0.0.1:9100/";
    process.env.NEXT_PUBLIC_API_BASE = "http://127.0.0.1:8000";
    expect(resolveApiBase()).toBe("http://127.0.0.1:9100");
  });

  it("supports env-configurable default and long-operation timeouts", () => {
    process.env.NEXT_PUBLIC_SAG_REQUEST_TIMEOUT_MS = "45000";
    process.env.NEXT_PUBLIC_SAG_LONG_REQUEST_TIMEOUT_MS = "180000";
    expect(resolveRequestTimeoutMs("default")).toBe(45_000);
    expect(resolveRequestTimeoutMs("long")).toBe(180_000);
  });

  it("uses extended timeout (not rigid 30s) for long-running evalCompare requests", async () => {
    const timeoutSpy = vi.spyOn(AbortSignal, "timeout");
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          query: "test",
          results: [],
          judges: [],
          judge_enabled: false,
          judge_reason: null,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    await api.evalCompare({ query: "test", strategies: ["vector"] });
    expect(timeoutSpy).toHaveBeenCalled();
    const usedMs = timeoutSpy.mock.calls[0]?.[0] ?? 0;
    expect(usedMs).toBeGreaterThan(30_000);
  });
});
