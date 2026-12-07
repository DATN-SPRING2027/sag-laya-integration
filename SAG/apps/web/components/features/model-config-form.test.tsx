// @vitest-environment jsdom
import * as React from "react";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, describe, expect, it, vi } from "vitest";

import enMessages from "@/messages/en-US.json";
import { ModelConfigForm } from "./model-config-form";
import { api } from "@/lib/api";
import type { ModelConfig, ModelProviderSpec } from "@/lib/types";

(globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;

if (typeof globalThis.ResizeObserver === "undefined") {
  globalThis.ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
}

vi.mock("@/components/features/app-shell", () => ({
  useApp: () => ({
    refreshCapabilities: vi.fn().mockResolvedValue(undefined),
  }),
}));

const PROVIDERS: ModelProviderSpec[] = [
  {
    id: "openai",
    display_name: "OpenAI Compatible",
    protocol: "openai",
    default_model: "gpt-4o-mini",
    default_base_url: "https://api.openai.com/v1",
    default_context_window: 128000,
    default_temperature: 0.3,
    temperature_configurable: true,
    can_reuse_embedding_credentials: true,
    api_key_placeholder: "sk-...",
  },
];

const LEGACY_302_CONFIG = {
  llm_provider: "openai",
  llm_base_url: "https://api.302ai.cn/v1",
  llm_model: "gpt-4o-mini",
  llm_context_window: 128000,
  llm_effective_context_window: 64000,
  llm_temperature: 0.3,
  llm_max_tokens: 4096,
  llm_timeout_ms: 60000,
  llm_max_retries: 2,
  llm_api_key_set: true,
  decision_provider: "disabled",
  decision_model: "",
  siliconflow_api_key_set: false,
  embedding_model: "text-embedding-3-small",
  embedding_base_url: null,
  embedding_dimensions: null,
  embedding_api_key_set: true,
  document_parser: "auto",
  mineru_provider: "302",
  mineru_base_url: "https://api.302ai.cn",
  mineru_official_model: "vlm",
  mineru_api_key_set: false,
  effective_document_parser: "markitdown",
  document_extract_concurrency: 4,
  document_chunk_max_tokens: 1000,
  document_chunk_mode: "standard",
  search_strategy: "canonical_hybrid",
  search_top_k: 10,
  sag_language: "en",
  sources: {},
  locked_fields: [],
} as unknown as ModelConfig;

afterEach(() => {
  vi.restoreAllMocks();
  document.body.innerHTML = "";
});

describe("ModelConfigForm (official-only MinerU, i18n Decision Router, effective context window)", () => {
  it("normalizes legacy 302 MinerU config to official, exposes effective context window, removes Reuse 302 button, and renders localized English copy", async () => {
    vi.spyOn(api, "getModelConfig").mockResolvedValueOnce(LEGACY_302_CONFIG);
    vi.spyOn(api, "getModelProviders").mockResolvedValueOnce(PROVIDERS);

    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);

    await act(async () => {
      root.render(
        <NextIntlClientProvider locale="en-US" messages={enMessages}>
          <ModelConfigForm />
        </NextIntlClientProvider>,
      );
      await Promise.resolve();
      await Promise.resolve();
    });

    const text = container.textContent ?? "";
    expect(text).not.toContain("Reuse existing 302 key");
    expect(text).not.toContain("Mô hình quyết định");
    expect(text).not.toContain("Kiểm tra Decision Router");
    expect(text).not.toContain("Kiểm tra Kev-4B");

    const mineruUrlInput = container.querySelector<HTMLInputElement>("#mineru-url");
    expect(mineruUrlInput?.value).toBe("https://mineru.net/api/v4");
    expect(mineruUrlInput?.placeholder).toBe("https://mineru.net/api/v4");

    const effectiveCtxInput = container.querySelector<HTMLInputElement>("#llm-effective-ctxwin");
    expect(effectiveCtxInput).not.toBeNull();
    expect(effectiveCtxInput?.value).toBe("64000");

    act(() => root.unmount());
    container.remove();
  });
});
