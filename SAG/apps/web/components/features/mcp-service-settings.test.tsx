// @vitest-environment jsdom
import * as React from "react";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, describe, expect, it, vi } from "vitest";

import enMessages from "@/messages/en-US.json";
import { api } from "@/lib/api";
import { McpServiceSettings } from "@/components/features/mcp-service-settings";
import { SourceMcpCard } from "@/components/features/source-mcp-card";

async function flush() {
  await Promise.resolve();
  await Promise.resolve();
}

describe("McpServiceSettings & SourceMcpCard CodeMode descriptors", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    document.body.innerHTML = "";
  });

  it("renders CodeMode meta-tools, underlying capabilities, and CodeMode badge cleanly", async () => {
    vi.spyOn(api, "knowledgeMcp").mockResolvedValue({
      name: "SAG Knowledge Base",
      scope: "knowledge_base",
      source_count: 3,
      mode: "codemode",
      tools: ["search_tools", "execute_code"],
      tool_details: [
        { name: "search_tools", label: "Discover", description: "Search SAG tools." },
        { name: "execute_code", label: "Execute", description: "Run Monty Python." },
      ],
      underlying_tools: ["list_sources", "search"],
      underlying_tool_details: [
        { name: "list_sources", label: "List sources", description: "List sources." },
        { name: "search", label: "Semantic search", description: "Search docs." },
      ],
      legacy_mode_enabled: false,
      http: {
        transport: "streamable-http",
        url: "https://sag.test/mcp/",
        headers: { Authorization: "Bearer <SAG_TOKEN>" },
        note: "CodeMode enabled.",
      },
      stdio: { available: false, note: "stdio disabled." },
    });

    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);

    await act(async () => {
      root.render(
        <NextIntlClientProvider locale="en-US" messages={enMessages}>
          <McpServiceSettings />
        </NextIntlClientProvider>,
      );
      await flush();
    });

    const text = container.textContent ?? "";
    expect(text).toContain("CodeMode");
    expect(text).toContain("search_tools");
    expect(text).toContain("execute_code");
    expect(text).toContain("list_sources");
    expect(text).toContain("2 tools");
    expect(text).toContain("2 capabilities");

    await act(async () => {
      root.unmount();
    });
  });

  it("renders SourceMcpCard with CodeMode meta-tools and underlying capabilities section", async () => {
    vi.spyOn(api, "sourceMcp").mockResolvedValue({
      source_id: "src-1",
      source_name: "Architecture Source",
      mode: "codemode",
      tools: ["search_tools", "execute_code"],
      tool_details: [
        { name: "search_tools", label: "Discover", description: "Search SAG tools." },
        { name: "execute_code", label: "Execute", description: "Run Monty Python." },
      ],
      underlying_tools: ["search"],
      underlying_tool_details: [
        { name: "search", label: "Semantic search", description: "Search docs." },
      ],
      legacy_mode_enabled: false,
      http: {
        transport: "streamable-http",
        url: "https://sag.test/mcp/?source_id=src-1",
        note: "Scoped to source.",
      },
      stdio: { available: false, note: "stdio disabled." },
    });

    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);

    await act(async () => {
      root.render(
        <NextIntlClientProvider locale="en-US" messages={enMessages}>
          <SourceMcpCard sourceId="src-1" />
        </NextIntlClientProvider>,
      );
      await flush();
    });

    const text = container.textContent ?? "";
    expect(text).toContain("search_tools");
    expect(text).toContain("execute_code");
    expect(text).toContain("Underlying knowledge capabilities (1)");
    expect(text).toContain("Semantic search");

    await act(async () => {
      root.unmount();
    });
  });
});
