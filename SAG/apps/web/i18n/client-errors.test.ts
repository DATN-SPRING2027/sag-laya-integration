import { describe, expect, it } from "vitest";

import { clientErrorMessage, serverErrorMessage } from "./client-errors";

describe("client-errors localization & structured server error handling", () => {
  it("serves real Vietnamese messages and LLM Ask prompts for vi-VN instead of aliasing en-US", () => {
    const viAsk = clientErrorMessage("askEntity", { label: "Qdrant" }, "vi-VN");
    const enAsk = clientErrorMessage("askEntity", { label: "Qdrant" }, "en-US");
    expect(viAsk).not.toBe(enAsk);
    expect(viAsk).toContain("Qdrant");
    expect(viAsk).not.toContain("Organize the key facts");

    const viNotFound = clientErrorMessage("serverNotFound", {}, "vi-VN");
    const enNotFound = clientErrorMessage("serverNotFound", {}, "en-US");
    expect(viNotFound).not.toBe(enNotFound);
  });

  it("preserves actionable English/Vietnamese errors mentioning a CJK filename while still mapping predominantly Han legacy errors", () => {
    const actionable =
      "Conflict in '报告.pdf' cannot be reopened because side A is revoked";
    expect(
      serverErrorMessage("conflict", actionable, 409, "en-US"),
    ).toBe(actionable);
    expect(
      serverErrorMessage("conflict", actionable, 409, "vi-VN"),
    ).toBe(actionable);

    const legacyHan = "找不到请求的资源";
    expect(
      serverErrorMessage("not_found", legacyHan, 404, "en-US"),
    ).toBe(clientErrorMessage("serverNotFound", {}, "en-US"));
    expect(
      serverErrorMessage("not_found", legacyHan, 404, "vi-VN"),
    ).toBe(clientErrorMessage("serverNotFound", {}, "vi-VN"));
  });

  it("maps structured error codes cleanly when backend message is empty", () => {
    expect(serverErrorMessage("forbidden", "", 403, "en-US")).toBe(
      clientErrorMessage("serverForbidden", {}, "en-US"),
    );
    expect(serverErrorMessage("model_not_configured", "", 503, "vi-VN")).toBe(
      clientErrorMessage("serverConfiguration", {}, "vi-VN"),
    );
  });
});
