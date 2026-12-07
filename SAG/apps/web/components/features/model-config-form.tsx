"use client";

import * as React from "react";
import { Check, Plug, RotateCw, Save, Sparkles, X } from "lucide-react";
import { useTranslations } from "next-intl";
import { toast } from "sonner";

import { useApp } from "@/components/features/app-shell";
import { SettingsRow, SettingsSection } from "@/components/features/settings-section";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Slider } from "@/components/ui/slider";
import { Spinner } from "@/components/ui/spinner";
import { api, ApiError } from "@/lib/api";
import { isLlmConfigLocked } from "@/lib/model-config-lock";
import {
  MINERU_OFFICIAL_BASE_URL,
  normalizeMinerUProvider,
  sanitizeMinerUBaseUrl,
} from "@/lib/mineru-config";
import { getDiagnosticsStore } from "@/lib/diagnostics";
import type {
  DecisionProvider,
  MinerUProvider,
  ModelConfig,
  ModelConfigPatch,
  ModelProviderId,
  ModelProviderSpec,
} from "@/lib/types";
import { cn } from "@/lib/utils";

export function ModelConfigForm() {
  const t = useTranslations("ModelConfig");
  const { refreshCapabilities } = useApp();
  const [cfg, setCfg] = React.useState<ModelConfig | null>(null);
  const [providers, setProviders] = React.useState<ModelProviderSpec[]>([]);
  const [loadError, setLoadError] = React.useState<string | null>(null);
  const [saving, setSaving] = React.useState(false);
  const [testing, setTesting] = React.useState(false);
  const [testResult, setTestResult] = React.useState<{ ok: boolean; message: string } | null>(null);

  const [llmProvider, setLlmProvider] = React.useState<ModelProviderId>("openai");
  const [llmBaseUrl, setLlmBaseUrl] = React.useState("");
  const [llmKey, setLlmKey] = React.useState("");
  const [llmModel, setLlmModel] = React.useState("");
  const [temperature, setTemperature] = React.useState(0.3);
  const [maxTokens, setMaxTokens] = React.useState(20_000);
  const [timeoutMs, setTimeoutMs] = React.useState(60_000);
  const [maxRetries, setMaxRetries] = React.useState(2);
  const [ctxWindow, setCtxWindow] = React.useState(128000);
  const [effectiveCtxWindow, setEffectiveCtxWindow] = React.useState("");
  const [embModel, setEmbModel] = React.useState("");
  const [embBaseUrl, setEmbBaseUrl] = React.useState("");
  const [embKey, setEmbKey] = React.useState("");
  const [embDims, setEmbDims] = React.useState("");
  const [documentParser, setDocumentParser] =
    React.useState<ModelConfig["document_parser"]>("auto");
  const [mineruProvider, setMineruProvider] =
    React.useState<MinerUProvider>("official");
  const [mineruBaseUrl, setMineruBaseUrl] = React.useState("");
  const [mineruOfficialModel, setMineruOfficialModel] =
    React.useState<ModelConfig["mineru_official_model"]>("vlm");
  const [mineruKey, setMineruKey] = React.useState("");
  const [decisionProvider, setDecisionProvider] =
    React.useState<DecisionProvider>("disabled");
  const [decisionModel, setDecisionModel] = React.useState("");
  const [siliconflowKey, setSiliconflowKey] = React.useState("");

  const [decisionTestQuery, setDecisionTestQuery] = React.useState(() =>
    t("decisionRouterTestDefaultQuery"),
  );
  const [decisionTesting, setDecisionTesting] = React.useState(false);
  const [decisionResult, setDecisionResult] = React.useState<{
    query: string;
    is_chitchat: boolean;
    need_retrieval: boolean;
    suggested_strategy: string;
    domain: string;
    confidence: number;
    latency_ms: number;
    model: string;
    fallback_used: boolean;
    fallback_reason: string | null;
  } | null>(null);

  async function testDecisionRouter() {
    if (!decisionTestQuery.trim()) return;
    setDecisionTesting(true);
    try {
      const res = await api.routeDecision(decisionTestQuery.trim());
      setDecisionResult(res);
      if (res.fallback_used) {
        toast.warning(
          t("decisionRouterFallbackToast", {
            reason: res.fallback_reason ?? t("decisionRouterUnknownReason"),
          }),
        );
      } else {
        toast.success(
          t("decisionRouterSuccessToast", {
            model: res.model,
            latency: res.latency_ms,
          }),
        );
      }
    } catch (err) {
      toast.error(err instanceof ApiError ? err.message : t("decisionRouterErrorToast"));
    } finally {
      setDecisionTesting(false);
    }
  }

  const hydrate = React.useCallback((config: ModelConfig) => {
    setCfg(config);
    setLlmProvider(config.llm_provider);
    setLlmBaseUrl(config.llm_base_url ?? "");
    setLlmModel(config.llm_model);
    setTemperature(config.llm_temperature);
    setMaxTokens(config.llm_max_tokens);
    setTimeoutMs(config.llm_timeout_ms ?? 60_000);
    setMaxRetries(config.llm_max_retries ?? 2);
    setCtxWindow(config.llm_context_window ?? 128000);
    setEffectiveCtxWindow(
      config.llm_effective_context_window != null
        ? String(config.llm_effective_context_window)
        : "",
    );
    setEmbModel(config.embedding_model);
    setEmbBaseUrl(config.embedding_base_url ?? "");
    setEmbDims(config.embedding_dimensions != null ? String(config.embedding_dimensions) : "");
    setDocumentParser(config.document_parser);
    setMineruProvider(normalizeMinerUProvider(config.mineru_provider));
    setMineruBaseUrl(sanitizeMinerUBaseUrl(config.mineru_base_url));
    setMineruOfficialModel(config.mineru_official_model ?? "vlm");
    setDecisionProvider(config.decision_provider ?? "disabled");
    setDecisionModel(config.decision_model ?? "");
    setSiliconflowKey("");
    setLlmKey("");
    setEmbKey("");
    setMineruKey("");
  }, []);

  const load = React.useCallback(async () => {
    setLoadError(null);
    try {
      const [config, providerCatalog] = await Promise.all([
        api.getModelConfig(),
        api.getModelProviders(),
      ]);
      if (!providerCatalog.some((provider) => provider.id === config.llm_provider)) {
        throw new Error("Configured model provider is missing from the provider catalog");
      }
      setProviders(providerCatalog);
      hydrate(config);
      getDiagnosticsStore().record("model.load", {
        llm_provider: config.llm_provider,
        llm_base_url: config.llm_base_url,
        llm_model: config.llm_model,
        llm_context_window: config.llm_context_window,
        llm_effective_context_window: config.llm_effective_context_window ?? null,
        llm_temperature: config.llm_temperature,
        llm_max_tokens: config.llm_max_tokens,
        llm_timeout_ms: config.llm_timeout_ms,
        llm_max_retries: config.llm_max_retries,
        embedding_model: config.embedding_model,
        embedding_base_url: config.embedding_base_url,
        embedding_dimensions: config.embedding_dimensions,
        document_parser: config.document_parser,
        mineru_provider: normalizeMinerUProvider(config.mineru_provider),
        mineru_base_url: sanitizeMinerUBaseUrl(config.mineru_base_url) || null,
        mineru_official_model: config.mineru_official_model,
      });
    } catch (error) {
      setLoadError(error instanceof ApiError ? error.message : t("loadFailed"));
    }
  }, [hydrate, t]);

  React.useEffect(() => {
    void load();
  }, [load]);

  function currentPatch(): ModelConfigPatch {
    const parsedEffectiveCtx = effectiveCtxWindow.trim()
      ? Math.min(2_000_000, Math.max(2048, Number(effectiveCtxWindow) || 2048))
      : null;
    const sanitizedMineruUrl = sanitizeMinerUBaseUrl(mineruBaseUrl) || null;
    const patch: ModelConfigPatch = {
      llm_provider: llmProvider,
      llm_base_url: llmBaseUrl.trim() || null,
      llm_model: llmModel.trim(),
      llm_temperature: temperature,
      llm_max_tokens: maxTokens,
      llm_timeout_ms: timeoutMs,
      llm_max_retries: maxRetries,
      llm_context_window: ctxWindow,
      llm_effective_context_window: parsedEffectiveCtx,
      decision_provider: decisionProvider,
      embedding_model: embModel.trim(),
      embedding_base_url: embBaseUrl.trim(),
      embedding_dimensions: embDims.trim() ? Number(embDims) : null,
      document_parser: documentParser,
      mineru_provider: mineruProvider,
      mineru_base_url: sanitizedMineruUrl,
      mineru_official_model: mineruOfficialModel,
    };
    if (decisionModel.trim()) patch.decision_model = decisionModel.trim();
    if (llmKey.trim()) patch.llm_api_key = llmKey.trim();
    if (siliconflowKey.trim()) patch.siliconflow_api_key = siliconflowKey.trim();
    if (embKey.trim()) patch.embedding_api_key = embKey.trim();
    if (mineruKey.trim()) patch.mineru_api_key = mineruKey.trim();
    return patch;
  }

  async function save() {
    setSaving(true);
    setTestResult(null);
    try {
      const patch = currentPatch();
      const { config } = await api.saveModelConfig(patch);
      hydrate(config);
      await refreshCapabilities();
      getDiagnosticsStore().record("model.save", {
        llm_provider: config.llm_provider,
        llm_base_url: config.llm_base_url,
        llm_model: config.llm_model,
        llm_context_window: config.llm_context_window,
        llm_effective_context_window: config.llm_effective_context_window ?? null,
        llm_temperature: config.llm_temperature,
        llm_max_tokens: config.llm_max_tokens,
        llm_timeout_ms: config.llm_timeout_ms,
        llm_max_retries: config.llm_max_retries,
        decision_provider: config.decision_provider,
        decision_model: config.decision_model,
        embedding_model: config.embedding_model,
        embedding_base_url: config.embedding_base_url,
        embedding_dimensions: config.embedding_dimensions,
        document_parser: config.document_parser,
        mineru_provider: normalizeMinerUProvider(config.mineru_provider),
        mineru_base_url: sanitizeMinerUBaseUrl(config.mineru_base_url) || null,
        mineru_official_model: config.mineru_official_model,
        llm_api_key_changed: Boolean(llmKey.trim()),
        siliconflow_api_key_changed: Boolean(siliconflowKey.trim()),
        embedding_api_key_changed: Boolean(embKey.trim()),
        mineru_api_key_changed: Boolean(mineruKey.trim()),
      });
      toast.success(t("saved"));
    } catch (error) {
      toast.error(error instanceof ApiError ? error.message : t("saveFailed"));
    } finally {
      setSaving(false);
    }
  }

  async function test() {
    setTesting(true);
    setTestResult(null);
    try {
      const result = await api.testModelConfig(currentPatch());
      setTestResult(result);
      getDiagnosticsStore().record("model.test", {
        ok: result.ok,
        message: result.message,
      });
    } catch (error) {
      const message = error instanceof ApiError ? error.message : t("testFailed");
      setTestResult({ ok: false, message });
      getDiagnosticsStore().record("model.test", {
        ok: false,
        message,
      });
    } finally {
      setTesting(false);
    }
  }

  function changeProvider(value: string) {
    const next = providers.find((provider) => provider.id === value);
    const current = providers.find((provider) => provider.id === llmProvider);
    if (!next) return;
    const knownUrls = new Set(
      providers.map((provider) => provider.default_base_url).filter(Boolean),
    );
    const knownModels = new Set(providers.map((provider) => provider.default_model));
    const knownContextWindows = new Set(
      providers.map((provider) => provider.default_context_window),
    );
    if (!llmBaseUrl.trim() || knownUrls.has(llmBaseUrl.trim())) {
      setLlmBaseUrl(next.default_base_url ?? "");
    }
    if (!llmModel.trim() || knownModels.has(llmModel.trim())) {
      setLlmModel(next.default_model);
    }
    if (knownContextWindows.has(ctxWindow)) {
      setCtxWindow(next.default_context_window);
    }
    if (
      !next.temperature_configurable ||
      !current ||
      !current.temperature_configurable ||
      temperature === current.default_temperature
    ) {
      setTemperature(next.default_temperature);
    }
    setLlmProvider(next.id);
    setTestResult(null);
  }

  if (loadError) {
    return (
      <SettingsSection title={t("title")} description={t("description")}>
        <div className="p-4 sm:p-5">
          <Alert variant="destructive">
            <AlertTitle>{t("loadErrorTitle")}</AlertTitle>
            <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
              <span>{loadError}</span>
              <Button type="button" variant="outline" size="sm" onClick={() => void load()}>
                <RotateCw />
                {t("retry")}
              </Button>
            </AlertDescription>
          </Alert>
        </div>
      </SettingsSection>
    );
  }

  if (!cfg || providers.length === 0) {
    return (
      <div className="flex flex-col gap-6">
        {[
          [t("generationTitle"), t("generationLoading")],
          [t("embeddingTitle"), t("embeddingLoading")],
          [t("parserTitle"), t("parserLoading")],
        ].map(([title, description]) => (
          <SettingsSection key={title} title={title} description={description}>
            <div className="grid gap-3 p-4 sm:grid-cols-2 sm:p-5">
              <Skeleton className="h-16 w-full" />
              <Skeleton className="h-16 w-full" />
            </div>
          </SettingsSection>
        ))}
      </div>
    );
  }

  const providerSpec = providers.find((provider) => provider.id === llmProvider)!;
  const llmLocked = isLlmConfigLocked(cfg);
  const decisionConfigDirty =
    decisionProvider !== cfg.decision_provider ||
    decisionModel.trim() !== cfg.decision_model ||
    Boolean(siliconflowKey.trim());

  const keyPlaceholder = (isSet: boolean) => (isSet ? t("keyConfigured") : "sk-…");
  const generationKeyPlaceholder =
    cfg.llm_api_key_set && cfg.llm_provider === llmProvider
      ? t("keyConfigured")
      : providerSpec.api_key_placeholder;

  return (
    <div className="flex flex-col gap-6">
      {llmLocked && (
        <Alert>
          <AlertTitle>{t("deploymentLockTitle")}</AlertTitle>
          <AlertDescription>{t("deploymentLockDescription")}</AlertDescription>
        </Alert>
      )}
      <SettingsSection title={t("generationTitle")} description={t("generationDescription")}>
        <SettingsRow title={t("connectionTitle")} description={t("connectionDescription")}>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field>
              <FieldLabel htmlFor="llm-provider">{t("provider")}</FieldLabel>
              <Select value={llmProvider} onValueChange={changeProvider} disabled={llmLocked}>
                <SelectTrigger id="llm-provider">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {providers.map((provider) => (
                    <SelectItem key={provider.id} value={provider.id}>
                      {provider.display_name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <FieldDescription>{t(`providerDescription.${llmProvider}`)}</FieldDescription>
            </Field>
            <Field>
              <FieldLabel htmlFor="llm-url">Base URL</FieldLabel>
              <Input
                id="llm-url"
                value={llmBaseUrl}
                disabled={llmLocked}
                onChange={(event) => setLlmBaseUrl(event.target.value)}
                placeholder={providerSpec.default_base_url ?? t("officialEndpoint")}
              />
              <FieldDescription>{t(`baseUrlDescription.${llmProvider}`)}</FieldDescription>
            </Field>
            <Field>
              <FieldLabel htmlFor="llm-key">API Key</FieldLabel>
              <Input
                id="llm-key"
                type="password"
                autoComplete="off"
                value={llmKey}
                disabled={llmLocked}
                onChange={(event) => setLlmKey(event.target.value)}
                placeholder={generationKeyPlaceholder}
              />
              <FieldDescription>
                {cfg.llm_provider !== llmProvider && cfg.llm_api_key_set
                  ? t("providerChangedKeyDescription")
                  : t("secretDescription")}
              </FieldDescription>
            </Field>
          </div>
        </SettingsRow>

        <SettingsRow title={t("generationParams")} description={t("generationParamsDescription")}>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field>
              <FieldLabel htmlFor="llm-model">{t("model")}</FieldLabel>
              <Input
                id="llm-model"
                value={llmModel}
                disabled={llmLocked}
                onChange={(event) => setLlmModel(event.target.value)}
                placeholder={providerSpec.default_model}
              />
            </Field>
            <Field>
              <FieldLabel htmlFor="llm-ctxwin">{t("contextWindow")}</FieldLabel>
              <Input
                id="llm-ctxwin"
                type="number"
                min={1024}
                max={2000000}
                value={ctxWindow}
                disabled={llmLocked}
                onChange={(event) =>
                  setCtxWindow(Math.max(1024, Number(event.target.value) || 1024))
                }
              />
              <FieldDescription>{t("contextWindowDescription")}</FieldDescription>
            </Field>
            <Field>
              <FieldLabel htmlFor="llm-effective-ctxwin">
                {t("effectiveContextWindow")}
              </FieldLabel>
              <Input
                id="llm-effective-ctxwin"
                type="number"
                min={2048}
                max={2000000}
                value={effectiveCtxWindow}
                disabled={llmLocked}
                onChange={(event) => setEffectiveCtxWindow(event.target.value)}
                placeholder={t("effectiveContextWindowPlaceholder")}
              />
              <FieldDescription>{t("effectiveContextWindowDescription")}</FieldDescription>
            </Field>
            <Field>
              <FieldLabel htmlFor="llm-maxtok">{t("maxOutputTokens")}</FieldLabel>
              <Input
                id="llm-maxtok"
                type="number"
                min={1}
                max={32768}
                value={maxTokens}
                disabled={llmLocked}
                onChange={(event) =>
                  setMaxTokens(Math.max(1, Number(event.target.value) || 1))
                }
              />
            </Field>
            <Field>
              <FieldLabel>
                {t("temperature", {
                  value: (
                    providerSpec.temperature_configurable
                      ? temperature
                      : providerSpec.default_temperature
                  ).toFixed(1),
                })}
              </FieldLabel>
              <div className="flex h-9 items-center">
                <Slider
                  value={[
                    providerSpec.temperature_configurable
                      ? temperature
                      : providerSpec.default_temperature,
                  ]}
                  min={0}
                  max={2}
                  step={0.1}
                  disabled={llmLocked || !providerSpec.temperature_configurable}
                  onValueChange={([value]) => setTemperature(value)}
                />
              </div>
              <FieldDescription>
                {t(
                  !providerSpec.temperature_configurable
                    ? "fixedTemperatureDescription"
                    : "temperatureDescription",
                )}
              </FieldDescription>
            </Field>
            <Field>
              <FieldLabel htmlFor="llm-timeout">{t("timeout")}</FieldLabel>
              <Input
                id="llm-timeout"
                type="number"
                min={1000}
                max={600000}
                step={1000}
                value={timeoutMs}
                disabled={llmLocked}
                onChange={(event) =>
                  setTimeoutMs(
                    Math.min(600000, Math.max(1000, Number(event.target.value) || 1000)),
                  )
                }
              />
              <FieldDescription>{t("timeoutDescription")}</FieldDescription>
            </Field>
            <Field>
              <FieldLabel htmlFor="llm-retries">{t("retries")}</FieldLabel>
              <Input
                id="llm-retries"
                type="number"
                min={0}
                max={10}
                step={1}
                value={maxRetries}
                disabled={llmLocked}
                onChange={(event) =>
                  setMaxRetries(Math.min(10, Math.max(0, Number(event.target.value) || 0)))
                }
              />
              <FieldDescription>{t("retriesDescription")}</FieldDescription>
            </Field>
          </div>
        </SettingsRow>
      </SettingsSection>

      <SettingsSection title={t("embeddingTitle")} description={t("embeddingDescription")}>
        <SettingsRow
          title={t("modelAndConnection")}
          description={t(
            providerSpec.can_reuse_embedding_credentials
              ? "embeddingConnectionDescription"
              : "embeddingNativeConnectionDescription",
          )}
        >
          <div className="grid gap-4 sm:grid-cols-2">
            <Field>
              <FieldLabel htmlFor="emb-model">{t("model")}</FieldLabel>
              <Input
                id="emb-model"
                value={embModel}
                onChange={(event) => setEmbModel(event.target.value)}
                placeholder="bge-large-zh-v1.5"
              />
            </Field>
            <Field>
              <FieldLabel htmlFor="emb-dims">{t("dimensions")}</FieldLabel>
              <Input
                id="emb-dims"
                type="number"
                min={1}
                max={8192}
                value={embDims}
                onChange={(event) => setEmbDims(event.target.value)}
                placeholder={t("modelDefault")}
              />
            </Field>
            <Field>
              <FieldLabel htmlFor="emb-url">{t("optionalBaseUrl")}</FieldLabel>
              <Input
                id="emb-url"
                value={embBaseUrl}
                onChange={(event) => setEmbBaseUrl(event.target.value)}
                placeholder={t("embeddingBaseUrlPlaceholder")}
              />
            </Field>
            <Field>
              <FieldLabel htmlFor="emb-key">{t("optionalApiKey")}</FieldLabel>
              <Input
                id="emb-key"
                type="password"
                autoComplete="off"
                value={embKey}
                onChange={(event) => setEmbKey(event.target.value)}
                placeholder={
                  cfg.embedding_api_key_set
                    ? t("keyConfigured")
                    : providerSpec.can_reuse_embedding_credentials
                      ? t("reuseGeneration")
                      : t("separateEmbeddingKey")
                }
              />
            </Field>
          </div>
        </SettingsRow>
      </SettingsSection>

      <SettingsSection
        title={t("parserTitle")}
        description={t("parserDescription")}
      >
        <SettingsRow title={t("parserEngine")} description={t("parserEngineDescription")}>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field>
              <FieldLabel htmlFor="document-parser">{t("parserMethod")}</FieldLabel>
              <Select
                value={documentParser}
                onValueChange={(value) =>
                  setDocumentParser(value as ModelConfig["document_parser"])
                }
              >
                <SelectTrigger id="document-parser">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">{t("autoRecommended")}</SelectItem>
                  <SelectItem value="markitdown">MarkItDown</SelectItem>
                  <SelectItem value="mineru">MinerU</SelectItem>
                </SelectContent>
              </Select>
              <FieldDescription>
                {documentParser === "auto"
                  ? t("autoDescription")
                  : documentParser === "markitdown"
                    ? t("markitdownDescription")
                    : t("mineruDescription")}
              </FieldDescription>
            </Field>
            <Field>
              <FieldLabel htmlFor="mineru-provider">{t("mineruProvider")}</FieldLabel>
              <Select
                value={mineruProvider}
                onValueChange={() => {
                  setMineruProvider("official");
                  setTestResult(null);
                }}
              >
                <SelectTrigger id="mineru-provider">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="official">{t("mineruProviderOfficial")}</SelectItem>
                </SelectContent>
              </Select>
            </Field>
            <Field>
              <FieldLabel htmlFor="mineru-model">{t("mineruModel")}</FieldLabel>
              <Select
                value={mineruOfficialModel}
                onValueChange={(value) => {
                  setMineruOfficialModel(
                    value as ModelConfig["mineru_official_model"],
                  );
                }}
              >
                <SelectTrigger id="mineru-model">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="vlm">VLM</SelectItem>
                  <SelectItem value="pipeline">Pipeline</SelectItem>
                </SelectContent>
              </Select>
            </Field>
            <Field>
              <FieldLabel htmlFor="mineru-url">MinerU Base URL</FieldLabel>
              <Input
                id="mineru-url"
                value={mineruBaseUrl}
                onChange={(event) => setMineruBaseUrl(event.target.value)}
                placeholder={MINERU_OFFICIAL_BASE_URL}
              />
              <FieldDescription>{t("mineruOfficialPricing")}</FieldDescription>
            </Field>
            <Field>
              <FieldLabel htmlFor="mineru-key">MinerU API Key</FieldLabel>
              <Input
                id="mineru-key"
                type="password"
                autoComplete="off"
                value={mineruKey}
                onChange={(event) => setMineruKey(event.target.value)}
                placeholder={keyPlaceholder(cfg.mineru_api_key_set)}
              />
              <FieldDescription>{t("secretDescription")}</FieldDescription>
            </Field>
          </div>
        </SettingsRow>
      </SettingsSection>

      <SettingsSection
        title={t("decisionRouterTitle")}
        description={t("decisionRouterDescription")}
      >
        <SettingsRow
          title={t("decisionRouterRowTitle")}
          description={t("decisionRouterRowDescription")}
        >
          <div className="flex flex-col gap-4">
            <div className="grid gap-4 sm:grid-cols-2">
              <Field>
                <FieldLabel htmlFor="decision-provider">
                  {t("decisionRouterProviderLabel")}
                </FieldLabel>
                <Select
                  value={decisionProvider}
                  onValueChange={(value) => setDecisionProvider(value as DecisionProvider)}
                  disabled={llmLocked}
                >
                  <SelectTrigger id="decision-provider">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="disabled">{t("decisionRouterDisabled")}</SelectItem>
                    <SelectItem value="llm">{t("decisionRouterMainLlm")}</SelectItem>
                    <SelectItem value="siliconflow">{t("decisionRouterSiliconFlow")}</SelectItem>
                    <SelectItem value="openai_compatible">
                      {t("decisionRouterOpenAiCompatible")}
                    </SelectItem>
                  </SelectContent>
                </Select>
                <FieldDescription>
                  {decisionProvider === "disabled"
                    ? t("decisionRouterDisabledDescription")
                    : decisionProvider === "llm"
                      ? t("decisionRouterMainLlmDescription")
                      : cfg.siliconflow_api_key_set || siliconflowKey.trim()
                        ? t("decisionRouterKeyConfigured")
                        : t("decisionRouterKeyMissing")}
                </FieldDescription>
              </Field>
              {(decisionProvider === "siliconflow" ||
                decisionProvider === "openai_compatible") && (
                <Field>
                  <FieldLabel htmlFor="decision-model">
                    {t("decisionRouterModelLabel")}
                  </FieldLabel>
                  <Input
                    id="decision-model"
                    value={decisionModel}
                    disabled={llmLocked}
                    onChange={(event) => setDecisionModel(event.target.value)}
                    placeholder={t("decisionRouterModelPlaceholder")}
                  />
                </Field>
              )}
              {(decisionProvider === "siliconflow" ||
                decisionProvider === "openai_compatible") && (
                <Field className="sm:col-span-2">
                  <FieldLabel htmlFor="siliconflow-key">
                    {t("decisionRouterApiKeyLabel")}
                  </FieldLabel>
                  <Input
                    id="siliconflow-key"
                    type="password"
                    autoComplete="off"
                    value={siliconflowKey}
                    disabled={llmLocked}
                    onChange={(event) => setSiliconflowKey(event.target.value)}
                    placeholder={cfg.siliconflow_api_key_set ? t("keyConfigured") : "sk-…"}
                  />
                  <FieldDescription>
                    {t("decisionRouterSecretDescription")}
                  </FieldDescription>
                </Field>
              )}
            </div>

            <div className="rounded-lg border bg-muted/30 p-3.5">
              <div className="text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-2">
                {t("decisionRouterTestTitle")}
              </div>
              <div className="flex flex-col gap-2 sm:flex-row">
                <Input
                  value={decisionTestQuery}
                  onChange={(event) => setDecisionTestQuery(event.target.value)}
                  placeholder={t("decisionRouterTestPlaceholder")}
                  className="flex-1 text-sm"
                  onKeyDown={(event) => {
                    if (event.key === "Enter") {
                      event.preventDefault();
                      void testDecisionRouter();
                    }
                  }}
                />
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={decisionTesting || saving || decisionConfigDirty || !decisionTestQuery.trim()}
                  onClick={() => void testDecisionRouter()}
                  className="whitespace-nowrap"
                >
                  {decisionTesting ? <Spinner /> : <Sparkles className="size-4" />}
                  {t("decisionRouterTestButton")}
                </Button>
              </div>

              {decisionResult && (
                <div className="mt-3 rounded-md border bg-background p-3 text-xs flex flex-col gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-semibold text-foreground">
                      {t("decisionRouterResultLabel")}
                    </span>
                    <span className="rounded bg-muted px-2 py-0.5">
                      {t("decisionRouterModelBadge", { model: decisionResult.model })}
                    </span>
                    {decisionResult.fallback_used ? (
                      <span className="rounded bg-amber-500/10 px-2 py-0.5 text-amber-700 dark:text-amber-400">
                        {t("decisionRouterFallbackBadge", {
                          reason:
                            decisionResult.fallback_reason ??
                            t("decisionRouterUnknownReason"),
                        })}
                      </span>
                    ) : (
                      <>
                        <span className="rounded bg-muted px-2 py-0.5">
                          {t("decisionRouterIntentLabel")}{" "}
                          <strong className="text-foreground">
                            {decisionResult.is_chitchat
                              ? t("decisionRouterIntentChitchat")
                              : t("decisionRouterIntentRetrieval")}
                          </strong>
                        </span>
                        <span className="rounded bg-muted px-2 py-0.5">
                          {t("decisionRouterLatencyLabel")}{" "}
                          <strong className="text-foreground">
                            {decisionResult.latency_ms}ms
                          </strong>
                        </span>
                        <span className="rounded bg-muted px-2 py-0.5">
                          {t("decisionRouterConfidenceLabel")}{" "}
                          <strong className="text-foreground">
                            {(decisionResult.confidence * 100).toFixed(1)}%
                          </strong>
                        </span>
                      </>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        </SettingsRow>
      </SettingsSection>

      <div className="flex flex-wrap items-center justify-between gap-3 border-t pt-4">
        <div className="min-h-5 min-w-0">
          {testResult && (
            <span
              className={cn(
                "inline-flex items-center gap-1.5 text-sm",
                testResult.ok ? "text-success" : "text-destructive",
              )}
            >
              {testResult.ok ? <Check className="size-4" /> : <X className="size-4" />}
              {testResult.message}
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button type="button" onClick={test} variant="outline" disabled={llmLocked || testing || saving}>
            {testing ? <Spinner /> : <Plug />}
            {testing ? t("testing") : t("testGeneration")}
          </Button>
          <Button type="button" onClick={save} disabled={saving || testing}>
            {saving ? <Spinner /> : <Save />}
            {saving ? t("saving") : t("save")}
          </Button>
        </div>
      </div>
    </div>
  );
}
