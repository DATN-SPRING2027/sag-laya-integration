import assert from "node:assert/strict";
import test from "node:test";

import { loadDesktopConfig } from "../src/config.ts";
import { desktopWebEnvironment, localHttpOrigin } from "../src/runtime-policy.ts";

test("loadDesktopConfig reads host, ports, devWebUrl, and timeouts from env", () => {
  const cfg = loadDesktopConfig({
    SAG_DESKTOP_API_HOST: "127.0.0.1",
    SAG_DESKTOP_API_PORT: "8123",
    SAG_DESKTOP_WEB_PORT: "33000",
    SAG_DESKTOP_DEV_WEB_PORT: "3099",
    SAG_DESKTOP_STARTUP_TIMEOUT_MS: "90000",
  });
  assert.equal(cfg.apiHost, "127.0.0.1");
  assert.equal(cfg.apiPort, 8123);
  assert.equal(cfg.preferredWebPort, 33000);
  assert.equal(cfg.devWebUrl, "http://127.0.0.1:3099");
  assert.equal(cfg.startupTimeoutMs, 90_000);
});

test("desktopWebEnvironment wires SAG_API_INTERNAL_URL and SAG_API_URL to the runtime API port", () => {
  const apiUrl = localHttpOrigin("127.0.0.1", 8123);
  const env = desktopWebEnvironment(
    "/app/web",
    "/app/web/runtime_modules",
    "127.0.0.1",
    32100,
    apiUrl,
  );
  assert.equal(env.SAG_API_INTERNAL_URL, "http://127.0.0.1:8123");
  assert.equal(env.SAG_API_URL, "http://127.0.0.1:8123");
  assert.equal(env.HOSTNAME, "127.0.0.1");
  assert.equal(env.PORT, "32100");
});
