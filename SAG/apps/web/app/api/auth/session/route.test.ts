import { afterEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";

import { DELETE, GET, POST } from "./route";
import { getToken } from "@/lib/auth";

const SAMPLE_JWT = "eyJhbGciOiJIUzI1NiJ9.eyJhdXRoX21vZGUiOiJjb250aW51dW0ifQ.c2lnbmF0dXJl";

describe("SAG Web HttpOnly session route (SAG-SEC-005 / SEC-BE-001)", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    delete process.env.CONTINUUM_EXCHANGE_URL;
    delete process.env.NEXT_PUBLIC_CONTINUUM_EXCHANGE_URL;
    delete process.env.CONTINUUM_SSO_URL;
    delete process.env.NEXT_PUBLIC_CONTINUUM_SSO_URL;
  });

  it("exchanges Continuum one-time code server-side and sets HttpOnly SameSite=Lax cookie", async () => {
    process.env.CONTINUUM_EXCHANGE_URL = "http://localhost:3001/api/v1/ai-engine/auth/sag-exchange";
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ accessToken: SAMPLE_JWT, projectId: "proj-1" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const req = new NextRequest("https://sag.local/api/auth/session", {
      method: "POST",
      headers: { "Content-Type": "application/json", host: "sag.local", origin: "https://sag.local" },
      body: JSON.stringify({ code: "one-time-code-123", state: "state-abc" }),
    });
    const res = await POST(req);
    expect(res.status).toBe(200);
    expect(res.headers.get("cache-control")).toBe("no-store");
    expect(fetchMock).toHaveBeenCalledWith(
      "http://localhost:3001/api/v1/ai-engine/auth/sag-exchange",
      expect.objectContaining({ method: "POST" }),
    );
    const setCookie = res.headers.get("set-cookie") ?? "";
    expect(setCookie).toContain("HttpOnly");
    expect(setCookie.toLowerCase()).toContain("samesite=lax");
    expect(setCookie).toContain("Secure");
    expect(setCookie).toContain("Max-Age=900");
  });

  it("clears the HttpOnly cookie on DELETE and never exposes token via getToken()", async () => {
    const req = new NextRequest("http://localhost:3002/api/auth/session", {
      method: "DELETE",
      headers: { host: "localhost:3002", origin: "http://localhost:3002" },
    });
    const res = await DELETE(req);
    expect(res.status).toBe(200);
    const setCookie = res.headers.get("set-cookie") ?? "";
    expect(setCookie).toContain("HttpOnly");
    expect(setCookie).toContain("Max-Age=0");

    const getRes = await GET(new NextRequest("http://localhost:3002/api/auth/session"));
    expect(await getRes.json()).toEqual({ authenticated: false });
    expect(getToken()).toBeNull();
  });

  it("returns 503 instead of posting SSO code to login page when CONTINUUM_SSO_URL lacks /sag-login suffix", async () => {
    process.env.CONTINUUM_SSO_URL = "http://localhost:3001/custom-sso?next=sag";
    const fetchMock = vi.spyOn(globalThis, "fetch");

    const req = new NextRequest("https://sag.local/api/auth/session", {
      method: "POST",
      headers: { "Content-Type": "application/json", host: "sag.local", origin: "https://sag.local" },
      body: JSON.stringify({ code: "one-time-code-xyz" }),
    });
    const res = await POST(req);
    expect(res.status).toBe(503);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("bounds session cookie Max-Age using the JWT exp claim", async () => {
    const expIn120s = Math.floor(Date.now() / 1000) + 120;
    const header = Buffer.from(JSON.stringify({ alg: "HS256" })).toString("base64url");
    const payload = Buffer.from(
      JSON.stringify({ auth_mode: "continuum", exp: expIn120s }),
    ).toString("base64url");
    const shortLivedJwt = `${header}.${payload}.sig`;

    const req = new NextRequest("https://sag.local/api/auth/session", {
      method: "POST",
      headers: { "Content-Type": "application/json", host: "sag.local", origin: "https://sag.local" },
      body: JSON.stringify({ token: shortLivedJwt }),
    });
    const res = await POST(req);
    expect(res.status).toBe(200);
    const setCookie = res.headers.get("set-cookie") ?? "";
    const maxAgeMatch = /Max-Age=(\d+)/i.exec(setCookie);
    expect(maxAgeMatch).not.toBeNull();
    const maxAge = Number(maxAgeMatch![1]);
    expect(maxAge).toBeGreaterThan(0);
    expect(maxAge).toBeLessThanOrEqual(120);
  });
});
