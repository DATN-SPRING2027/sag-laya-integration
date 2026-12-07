/** Format the local HTTP origin used by the desktop API and its consumers. */
export function localHttpOrigin(host: string, port: number): string {
  const authority = host.includes(":") && !host.startsWith("[")
    ? `[${host}]`
    : host;
  return `http://${authority}:${port}`;
}

/** Build backend environment values from the desktop runtime's selected API address. */
export function desktopApiEnvironment(
  host: string,
  port: number,
): Record<
  "SAG_DESKTOP_HOST" | "SAG_DESKTOP_PORT" | "SAG_DSH_PUBLIC_URL",
  string
> {
  return {
    SAG_DESKTOP_HOST: host,
    SAG_DESKTOP_PORT: String(port),
    SAG_DSH_PUBLIC_URL: localHttpOrigin(host, port),
  };
}

/** Build Next.js server environment wired dynamically to the runtime API origin. */
export function desktopWebEnvironment(
  webRoot: string,
  runtimeModulesPath: string,
  host: string,
  webPort: number,
  apiUrl: string,
): Record<
  | "NODE_ENV"
  | "HOSTNAME"
  | "NODE_PATH"
  | "PORT"
  | "SAG_WEB_ROOT"
  | "SAG_API_INTERNAL_URL"
  | "SAG_API_URL",
  string
> {
  return {
    NODE_ENV: "production",
    HOSTNAME: host,
    NODE_PATH: runtimeModulesPath,
    PORT: String(webPort),
    SAG_WEB_ROOT: webRoot,
    SAG_API_INTERNAL_URL: apiUrl,
    SAG_API_URL: apiUrl,
  };
}
