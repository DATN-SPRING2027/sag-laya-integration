import { describe, expect, it } from "vitest";

import {
  KNOWLEDGE_TOOL_NAMES,
  OPERATIONAL_TOOL_NAMES,
  citationsFromArtifacts,
  mergeCitations,
  reduceAgentRunSteps,
  toolScope,
} from "./agent-run-activity";
import type { MessageStep } from "./types";

describe("agent-run-activity (canonical knowledge & operational tools)", () => {
  it("exports all 5 canonical knowledge tool names and classifies every one as knowledge scope", () => {
    const expectedKnowledgeTools = [
      "search_context",
      "get_entity",
      "read_document_section",
      "expand_evidence",
      "list_documents",
    ];
    for (const toolName of expectedKnowledgeTools) {
      expect(KNOWLEDGE_TOOL_NAMES.has(toolName)).toBe(true);
      const step: MessageStep = {
        kind: "tool",
        step: 1,
        name: toolName,
        details: {
          sources: [{ id: "src-1", name: "Engineering Spec" }],
        },
      };
      expect(toolScope(step)).toEqual({
        kind: "knowledge",
        sources: [{ id: "src-1", name: "Engineering Spec" }],
      });
    }
  });

  it("classifies execute_code and search_tools cleanly as operational tools and web_search as internet", () => {
    expect(OPERATIONAL_TOOL_NAMES.has("execute_code")).toBe(true);
    expect(OPERATIONAL_TOOL_NAMES.has("search_tools")).toBe(true);

    expect(
      toolScope({ kind: "tool", step: 1, name: "execute_code" }),
    ).toEqual({ kind: "operational", sources: [] });
    expect(
      toolScope({ kind: "tool", step: 1, name: "search_tools" }),
    ).toEqual({ kind: "operational", sources: [] });
    expect(
      toolScope({ kind: "tool", step: 1, name: "web_search" }),
    ).toEqual({ kind: "internet", sources: [] });
  });

  it("preserves operational [Rn] citations from artifacts alongside internal citations", () => {
    const citations = citationsFromArtifacts({
      citations: [
        {
          n: 1,
          kind: "internal",
          chunk_id: "c1",
          heading: "Architecture",
          snippet: "Details",
          score: 0.9,
          source_id: "s1",
        },
        {
          ref: "R1",
          provenance: "operational_live",
          tool: "continuum_list_tasks",
          fetched_at: "2026-12-06T10:00:00Z",
          summary: "3 open sprint tasks",
          mapped: true,
          claim_level: "claim",
        },
      ],
    });

    expect(citations).toHaveLength(2);
    expect(citations[1]).toMatchObject({
      n: 1,
      kind: "operational",
      ref: "R1",
      provenance: "operational_live",
      tool: "continuum_list_tasks",
      summary: "3 open sprint tasks",
      mapped: true,
      claim_level: "claim",
    });

    const merged = mergeCitations([citations[0]], [citations[1]]);
    expect(merged).toHaveLength(2);
  });

  it("records count only when provided in tool.completed details", () => {
    const started = reduceAgentRunSteps(
      [],
      {
        version: 1,
        sequence: 1,
        timestamp: "2026-12-06T10:00:00Z",
        run_id: "r1",
        turn: 1,
        type: "tool.started",
        payload: { tool_call_id: "tc1", name: "list_documents" },
      },
      1000,
    );
    const completedWithCount = reduceAgentRunSteps(
      started,
      {
        version: 1,
        sequence: 2,
        timestamp: "2026-12-06T10:00:01Z",
        run_id: "r1",
        turn: 1,
        type: "tool.completed",
        payload: {
          tool_call_id: "tc1",
          name: "list_documents",
          duration_ms: 45,
          details: { count: 4 },
        },
      },
      1045,
    );
    expect(completedWithCount[0].count).toBe(4);

    const completedWithoutCount = reduceAgentRunSteps(
      [],
      {
        version: 1,
        sequence: 3,
        timestamp: "2026-12-06T10:00:02Z",
        run_id: "r1",
        turn: 1,
        type: "tool.completed",
        payload: {
          tool_call_id: "tc2",
          name: "get_time",
          duration_ms: 10,
          details: {},
        },
      },
      1055,
    );
    expect(completedWithoutCount[0].count).toBeUndefined();
  });
});
