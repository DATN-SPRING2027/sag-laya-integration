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

  it("matches backend parity for case-insensitive [r1]/[s1], reference definitions, CommonMark §4.5 fences, and paragraph-bounded backticks", () => {
    // 1. Case-insensitive [r1] / [s1] / [1, r2] normalized to uppercase R1 / S1 / R2
    const mixedBrackets = parseCitationBrackets(
      "Check [r1] [s1] and [1, r2] plus [R3, s2]; ignore arr[r1] and items[s1].",
    );
    expect(mixedBrackets.map((b) => b.tokens)).toEqual([
      [{ kind: "operational", ref: "R1" }],
      [{ kind: "session", ref: "S1" }],
      [
        { kind: "doc", number: "1" },
        { kind: "operational", ref: "R2" },
      ],
      [
        { kind: "operational", ref: "R3" },
        { kind: "session", ref: "S2" },
      ],
    ]);

    const lowerRefs = extractAnswerCitationRefs("Check [r1] [s1]");
    expect([...lowerRefs.docNumbers]).toEqual([]);
    expect([...lowerRefs.sessionRefs]).toEqual(["S1"]);
    expect([...lowerRefs.operationalRefs]).toEqual(["R1"]);

    // 2. Exclude Markdown reference definitions `[1]: https://...` / `mailto:...` while keeping prose colons
    const refDefRefs = extractAnswerCitationRefs(
      "See.\n\n[1]: https://example.com\n[2]: http://example.org\n[3]:   mailto:ops@example.com\n[R1]: HTTPS://example.com\n[4]:\nhttps://example.com",
    );
    expect([...refDefRefs.docNumbers]).toEqual([]);
    expect([...refDefRefs.sessionRefs]).toEqual([]);
    expect([...refDefRefs.operationalRefs]).toEqual([]);

    const proseColonRefs = extractAnswerCitationRefs("Per policy [1]: MFA is required.");
    expect([...proseColonRefs.docNumbers]).toEqual(["1"]);

    // 3. CommonMark §4.5: backtick fence info string cannot contain backticks
    const inlineTripleRefs = extractAnswerCitationRefs("```inline [1]```\nNext [2].");
    expect([...inlineTripleRefs.docNumbers]).toEqual(["2"]);
    expect([...inlineTripleRefs.sessionRefs]).toEqual([]);
    expect([...inlineTripleRefs.operationalRefs]).toEqual([]);

    // Tilde fences MAY contain backticks in info strings per CommonMark §4.5
    const tildeFenceRefs = extractAnswerCitationRefs("~~~`lang`\n[1]\n~~~\nNext [2].");
    expect([...tildeFenceRefs.docNumbers]).toEqual(["2"]);

    // 4. Paragraph-bounded unclosed single backtick does not swallow subsequent paragraphs or fences
    const strayBacktickRefs = extractAnswerCitationRefs("Stray ` backtick.\n\nReal [1].");
    expect([...strayBacktickRefs.docNumbers]).toEqual(["1"]);

    const strayThenCodeRefs = extractAnswerCitationRefs(
      "Stray ` backtick.\n\nCode `[2]` and real [1].",
    );
    expect([...strayThenCodeRefs.docNumbers]).toEqual(["1"]);

    const strayBeforeFenceRefs = extractAnswerCitationRefs(
      "Stray ` backtick.\n```\n[99]\n```\nReal [1].",
    );
    expect([...strayBeforeFenceRefs.docNumbers]).toEqual(["1"]);

    const sameParaMultilineCodeRefs = extractAnswerCitationRefs(
      "Check `code\n[99]` and [1].",
    );
    expect([...sameParaMultilineCodeRefs.docNumbers]).toEqual(["1"]);
  });

  it("stays strictly O(N) on 250-token adversarial citation and backtick strings", () => {
    const advUnclosedBracket = `[${"r1, ".repeat(250)}!`;
    const advRefLookahead = `[${"1, ".repeat(250)}1]: ${" ".repeat(250)}not-a-url`;
    const advBackticks = `${"` ".repeat(250)}\n\nReal [1].`;

    const start = performance.now();
    expect(parseCitationBrackets(advUnclosedBracket)).toEqual([]);
    expect(parseCitationBrackets(advRefLookahead)).toHaveLength(1);
    const refs = extractAnswerCitationRefs(advBackticks);
    const elapsedMs = performance.now() - start;

    expect([...refs.docNumbers]).toEqual(["1"]);
    expect(elapsedMs).toBeLessThan(50);
  });
});
