// @vitest-environment jsdom
import * as React from "react";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { NextIntlClientProvider } from "next-intl";
import { afterEach, describe, expect, it, vi } from "vitest";

import enMessages from "@/messages/en-US.json";
import {
  MarkdownContent,
  normalizeExplicitMathDelimiters,
} from "./markdown-content";
import type { Citation, SessionCitation } from "@/lib/types";

(globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;

function mountWithIntl(element: React.ReactElement) {
  const container = document.createElement("div");
  document.body.appendChild(container);
  const root = createRoot(container);
  act(() => {
    root.render(
      <NextIntlClientProvider locale="en-US" messages={enMessages}>
        {element}
      </NextIntlClientProvider>,
    );
  });
  return {
    container,
    unmount() {
      act(() => root.unmount());
      container.remove();
    },
  };
}

afterEach(() => {
  document.body.innerHTML = "";
});

describe("MarkdownContent (LaTeX math delimiter safety & operational [Rn] citations)", () => {
  it("preserves inline LaTeX across numbered lists while escaping literal currency and env vars", () => {
    const numberedMath = "1. Compute $A = 10$\n2. Compute $B = 20$";
    expect(normalizeExplicitMathDelimiters(numberedMath)).toBe(numberedMath);

    const digitMathList = "1. Evaluate $2x + 1$\n2. Evaluate $3y + 2$";
    expect(normalizeExplicitMathDelimiters(digitMathList)).toBe(digitMathList);

    const displayMath = "$$\n10 + 20 = 30\n$$";
    expect(normalizeExplicitMathDelimiters(displayMath)).toBe(displayMath);

    expect(normalizeExplicitMathDelimiters("Cost is $10 and $20.")).toBe(
      "Cost is \\$10 and \\$20.",
    );
    expect(normalizeExplicitMathDelimiters("Export $HOME and $PATH.")).toBe(
      "Export \\$HOME and \\$PATH.",
    );
  });

  it("renders interactive [1], [S1], [R1], and compound [1, R1] pills without mangling items[1] or [2026]", () => {
    const onDocClick = vi.fn();
    const citations: Citation[] = [
      {
        n: 1,
        kind: "internal",
        chunk_id: "chunk_1",
        source_id: "src_1",
        source_name: "Handbook",
        heading: "SLA",
        snippet: "Response time < 2h.",
        score: 0.9,
      },
      {
        n: 1,
        kind: "operational",
        ref: "R1",
        provenance: "operational_live",
        tool: "continuum_list_tasks",
        summary: "2 overdue tickets",
        chunk_id: null,
        source_id: null,
        heading: "continuum_list_tasks",
        snippet: "2 overdue tickets",
        score: 0,
      },
    ];
    const sessionCitations: SessionCitation[] = [
      {
        ref: "S1",
        index: 1,
        kind: "evidence_group",
        primaryTurnId: "turn_1",
        includedTurnIds: ["turn_1"],
        epistemicStatus: "CONFIRMED",
        closureReason: "direct_match",
        turns: [{ id: "turn_1", role: "user", excerpt: "Keep SLA strict", loaded: true }],
        mappedInAnswer: true,
      },
    ];

    const { container, unmount } = mountWithIntl(
      <MarkdownContent
        content="In [2026], items[1] uses SLA [1, R1], live query [R1], prior decision [S1], invalid [R99], and code `[1, R1]`."
        citations={citations}
        sessionCitations={sessionCitations}
        onCitationClick={onDocClick}
      />,
    );

    const buttons = Array.from(container.querySelectorAll("button"));
    expect(buttons.map((btn) => btn.textContent)).toEqual(["1", "R1", "R1", "S1"]);
    expect(container.textContent).toContain("items[1]");
    expect(container.textContent).toContain("[2026]");
    expect(container.textContent).toContain("[R99]");
    expect(container.querySelector("code")?.textContent).toBe("[1, R1]");

    act(() => {
      buttons[0].click();
    });
    expect(onDocClick).toHaveBeenCalledTimes(1);
    expect(onDocClick.mock.calls[0][0].chunk_id).toBe("chunk_1");
    unmount();
  });
});
