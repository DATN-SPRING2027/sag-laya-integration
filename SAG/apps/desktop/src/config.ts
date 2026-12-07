const DEFAULT_API_HOST = "127.0.0.1";
const DEFAULT_API_PORT = 8000;
const DEFAULT_WEB_PORT = 32100;
const DEFAULT_DEV_WEB_PORT = 3002;
const DEFAULT_STARTUP_TIMEOUT_MS = 45_000;
const DEFAULT_UPDATE_CHECK_DELAY_MS = 30_000;
const DEFAULT_UPDATE_CHECK_INTERVAL_MS = 6 * 60 * 60 * 1000;

function readPort(
  env: NodeJS.ProcessEnv,
  name: string,
  fallback: number,
): number {
  const value = env[name]?.trim();
  if (!value) return fallback;
  const parsed = Number.parseInt(value, 10);
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > 65535) {
    throw new Error(`${name} must be an integer between 1 and 65535`);
  }
  return parsed;
}

function readPositiveMs(
  env: NodeJS.ProcessEnv,
  name: string,
  fallback: number,
): number {
  const value = env[name]?.trim();
  if (!value) return fallback;
  const parsed = Number.parseInt(value, 10);
  if (!Number.isInteger(parsed) || parsed < 1) {
    throw new Error(`${name} must be a positive integer (milliseconds)`);
  }
  return parsed;
}

function readHost(
  env: NodeJS.ProcessEnv,
  name: string,
  fallback: string,
): string {
  const value = env[name]?.trim();
  return value || fallback;
}

export interface DesktopConfig {
  readonly apiHost: string;
  readonly apiPort: number;
  readonly preferredWebPort: number;
  readonly devWebUrl: string;
  readonly startupTimeoutMs: number;
  readonly updateCheckDelayMs: number;
  readonly updateCheckIntervalMs: number;
}

export function loadDesktopConfig(env: NodeJS.ProcessEnv = process.env): DesktopConfig {
  const apiHost = readHost(env, "SAG_DESKTOP_API_HOST", DEFAULT_API_HOST);
  const devWebPort = readPort(env, "SAG_DESKTOP_DEV_WEB_PORT", DEFAULT_DEV_WEB_PORT);
  const devWebUrl =
    env.SAG_DESKTOP_DEV_WEB_URL?.trim() || `http://${apiHost}:${devWebPort}`;
  return {
    apiHost,
    apiPort: readPort(env, "SAG_DESKTOP_API_PORT", DEFAULT_API_PORT),
    preferredWebPort: readPort(env, "SAG_DESKTOP_WEB_PORT", DEFAULT_WEB_PORT),
    devWebUrl,
    startupTimeoutMs: readPositiveMs(
      env,
      "SAG_DESKTOP_STARTUP_TIMEOUT_MS",
      DEFAULT_STARTUP_TIMEOUT_MS,
    ),
    updateCheckDelayMs: readPositiveMs(
      env,
      "SAG_DESKTOP_UPDATE_CHECK_DELAY_MS",
      DEFAULT_UPDATE_CHECK_DELAY_MS,
    ),
    updateCheckIntervalMs: readPositiveMs(
      env,
      "SAG_DESKTOP_UPDATE_CHECK_INTERVAL_MS",
      DEFAULT_UPDATE_CHECK_INTERVAL_MS,
    ),
  };
}

export const desktopConfig: DesktopConfig = loadDesktopConfig();
