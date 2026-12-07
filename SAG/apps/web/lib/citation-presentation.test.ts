import { describe, expect, it } from "vitest";

import {
  citationCopy,
  extractAnswerCitationRefs,
  parseCitationBrackets,
  stripCitationTransportTokens,
} from "./citation-presentation";

describe("citation-presentation (operational [Rn], compound citations & safe boundaries)", () => {
  it("parses [R1], [1, R1], [S1, R2] without mangling items[1] or prose years like [2026]", () => {
    const text =
      "In [2026], items[1] and matrix[R1] stay literal, while live tasks [R1] and hybrid evidence [1, R1] and [S1, R2] parse cleanly.";
    const brackets = parseCitationBrackets(text);
    expect(brackets.map((b) => b.raw)).toEqual(["[R1]", "[1, R1]", "[S1, R2]"]);
    expect(brackets[0].tokens).toEqual([{ kind: "operational", ref: "R1" }]);
    expect(brackets[1].tokens).toEqual([
      { kind: "doc", number: "1" },
      { kind: "operational", ref: "R1" },
    ]);
    expect(brackets[2].tokens).toEqual([
      { kind: "session", ref: "S1" },
      { kind: "operational", ref: "R2" },
    ]);

    const refs = extractAnswerCitationRefs(
      `${text}\nIgnore code \`[R3, 2]\` and fenced:\n\`\`\`ts\nconst x = items[1]; // [R4]\n\`\`\``,
    );
    expect([...refs.docNumbers]).toEqual(["1"]);
    expect([...refs.sessionRefs]).toEqual(["S1"]);
    expect([...refs.operationalRefs]).toEqual(["R1", "R2"]);
  });

  it("strips private-use transport tokens without deleting normal ASCII text like citeturn1", () => {
    expect(
      stripCitationTransportTokens(
        "Revenue grew \ue200cite\ue202turn0search1\ue201 by 12%.",
      ),
    ).toBe("Revenue grew by 12%.");
    expect(
      stripCitationTransportTokens("Variable citeturn1 and citeturn0search2 remain intact."),
    ).toBe("Variable citeturn1 and citeturn0search2 remain intact.");
  });

  it("formats operational citation copy cleanly", () => {
    const copy = citationCopy(
      {
        n: 1,
        kind: "operational",
        ref: "R1",
        provenance: "operational_live",
        tool: "continuum_list_tasks",
        fetched_at: "2026-12-06T10:00:00Z",
        summary: "Sprint 14 has 5 active tasks",
        chunk_id: null,
        heading: "continuum_list_tasks",
        snippet: "Sprint 14 has 5 active tasks",
        score: 0,
        source_id: null,
      },
      1,
    );
    expect(copy.mode).toBe("operational");
    expect(copy.title).toBe("continuum_list_tasks");
    expect(copy.body).toBe("Sprint 14 has 5 active tasks");
  });
});
