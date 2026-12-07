"use client";

import * as React from "react";
import { useTranslations } from "next-intl";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";

import { splitMarkdownBlocks } from "@/lib/markdown-blocks";
import {
  createInlineBacktickScanner,
  matchCodeFenceLine,
  parseCitationBrackets,
  sessionCitationPillClasses,
  stripLineCr,
  type ParsedCitationToken,
} from "@/lib/session-context-presentation";
import type { Citation, SessionCitation } from "@/lib/types";
import { cn } from "@/lib/utils";

type MdNode = {
  type?: string;
  value?: string;
  url?: string;
  title?: string | null;
  children?: MdNode[];
  data?: Record<string, unknown>;
};

type HastNode = {
  type?: string;
  value?: string;
  properties?: { className?: unknown };
  children?: HastNode[];
};

/** Convert paired LaTeX delimiters only; never infer math from its contents. */
export function normalizeExplicitMathDelimiters(content: string): string {
  let normalized = "";
  let codeFence: string | null = null;
  let linkDestinationDepth = 0;
  let autolinkDestination = false;
  const inlineBackticks = createInlineBacktickScanner(content);

  const hasOddBackslashRun = (index: number) => {
    let count = 0;
    for (let cursor = index; cursor >= 0 && content[cursor] === "\\"; cursor--) count++;
    return count % 2 === 1;
  };

  const isEscaped = (index: number) => {
    let count = 0;
    for (let cursor = index - 1; cursor >= 0 && content[cursor] === "\\"; cursor--) count++;
    return count % 2 === 1;
  };

  const findExplicitClose = (
    start: number,
    token: "\\)" | "\\]",
    inline: boolean,
  ) => {
    for (let cursor = start; cursor < content.length - 1; cursor++) {
      if (inline && content[cursor] === "\n") return -1;
      if (content[cursor] === "`") return -1;
      const lineStart = cursor === 0 || content[cursor - 1] === "\n";
      if (lineStart) {
        const nl = content.indexOf("\n", cursor);
        const rawEnd = nl === -1 ? content.length : nl;
        const lineContentEnd = stripLineCr(content, cursor, rawEnd);
        const fence = matchCodeFenceLine(content, cursor, lineContentEnd);
        if (fence && fence.validOpening) return -1;
      }
      if (content.startsWith(token, cursor) && hasOddBackslashRun(cursor)) return cursor;
    }
    return -1;
  };

  const findNextDollarOnSameLine = (start: number) => {
    for (let cursor = start; cursor < content.length; cursor++) {
      if (content[cursor] === "\n") return -1;
      if (content[cursor] === "$" && !isEscaped(cursor)) return cursor;
    }
    return -1;
  };

  // Strictly match same-line currency (`$10`, `$ 20`) or multi-char shell env vars (`$HOME`, `$API_KEY`).
  // Never cross newlines (`[ \t]*` instead of `\s*`) and never treat single-letter math vars like `$A = 10$` as env vars.
  const startsLiteralDollarToken = (value: string) => {
    return /^(?:[ \t]*\d|[A-Z][A-Z0-9_]+(?=$|[^A-Z0-9_]))/.test(value);
  };

  const isLiteralDollarOpenerAt = (dollarIndex: number) => {
    const prev = dollarIndex > 0 ? content[dollarIndex - 1] : "";
    const precededByMathContent = prev !== "" && !/[\s([{/,:;+\-=<>]/.test(prev);
    if (precededByMathContent) return false;
    return startsLiteralDollarToken(content.slice(dollarIndex + 1));
  };

  for (let index = 0; index < content.length;) {
    const lineStart = index === 0 || content[index - 1] === "\n";
    if (lineStart) {
      const newlineIndex = content.indexOf("\n", index);
      const lineEnd = newlineIndex === -1 ? content.length : newlineIndex + 1;
      const rawLineEnd = newlineIndex === -1 ? content.length : newlineIndex;
      const lineContentEnd = stripLineCr(content, index, rawLineEnd);
      const fence = matchCodeFenceLine(content, index, lineContentEnd);

      if (codeFence) {
        if (
          fence
          && codeFence[0] === fence.marker[0]
          && fence.marker.length >= codeFence.length
          && fence.validClosingTail
        ) {
          codeFence = null;
        }
        normalized += content.slice(index, lineEnd);
        index = lineEnd;
        continue;
      }

      if (fence && fence.validOpening) {
        codeFence = fence.marker;
        normalized += content.slice(index, lineEnd);
        index = lineEnd;
        continue;
      }

      if (/^ {0,3}\[[^\]\n]+\]:/.test(content.slice(index, lineContentEnd))) {
        normalized += content.slice(index, lineEnd);
        index = lineEnd;
        continue;
      }
    }

    if (content[index] === "`") {
      let runLength = 1;
      while (content[index + runLength] === "`") runLength++;
      const closingEnd = inlineBackticks.findClosingEnd(index, runLength);
      if (closingEnd !== -1) {
        normalized += content.slice(index, closingEnd);
        index = closingEnd;
        continue;
      }
      // Unclosed backtick run in this paragraph is literal prose (CommonMark §6.1).
      normalized += content.slice(index, index + runLength);
      index += runLength;
      continue;
    }

    if (autolinkDestination) {
      if (content[index] === ">" && !isEscaped(index)) autolinkDestination = false;
      normalized += content[index];
      index++;
      continue;
    }
    if (
      content[index] === "<"
      && /^(?:[A-Za-z][A-Za-z0-9+.-]{1,31}:|[^ <>@]+@)/.test(content.slice(index + 1))
    ) {
      autolinkDestination = true;
      normalized += content[index];
      index++;
      continue;
    }
    if (linkDestinationDepth > 0) {
      if (content[index] === "(" && !isEscaped(index)) linkDestinationDepth++;
      else if (content[index] === ")" && !isEscaped(index)) linkDestinationDepth--;
      normalized += content[index];
      index++;
      continue;
    }
    if (content[index] === "(" && content[index - 1] === "]" && !isEscaped(index)) {
      linkDestinationDepth = 1;
      normalized += content[index];
      index++;
      continue;
    }

    if (
      content.startsWith("\\(", index)
      && hasOddBackslashRun(index)
    ) {
      const closingIndex = findExplicitClose(index + 2, "\\)", true);
      if (closingIndex !== -1) {
        normalized += `$${content.slice(index + 2, closingIndex)}$`;
        index = closingIndex + 2;
        continue;
      }
      normalized += "\\\\(";
      index += 2;
      continue;
    }

    if (
      content.startsWith("\\[", index)
      && hasOddBackslashRun(index)
    ) {
      const closingIndex = findExplicitClose(index + 2, "\\]", false);
      if (closingIndex !== -1) {
        const math = content.slice(index + 2, closingIndex).replace(/^\s+|\s+$/g, "");
        normalized += `\n$$\n${math}\n$$\n`;
        index = closingIndex + 2;
        continue;
      }
      normalized += "\\\\[";
      index += 2;
      continue;
    }

    if (
      content[index] === "$"
      && !isEscaped(index)
    ) {
      // Preserve explicit display math delimiters `$$` untouched.
      if (content[index + 1] === "$") {
        normalized += "$$";
        index += 2;
        continue;
      }
      if (startsLiteralDollarToken(content.slice(index + 1))) {
        const closingIndex = findNextDollarOnSameLine(index + 1);
        if (closingIndex === -1 || isLiteralDollarOpenerAt(closingIndex)) {
          normalized += "\\$";
          index++;
          continue;
        }
      }
    }

    if (
      (content.startsWith("\\)", index) || content.startsWith("\\]", index))
      && hasOddBackslashRun(index)
    ) {
      normalized += `\\\\${content[index + 1]}`;
      index += 2;
      continue;
    }

    normalized += content[index];
    index++;
  }
  return normalized;
}

export function remarkCitationLinks(
  validNumbers: ReadonlySet<string>,
  validSessionRefs: ReadonlySet<string> = new Set(),
  validOperationalRefs: ReadonlySet<string> = new Set(),
) {
  const isTokenValid = (token: ParsedCitationToken): boolean =>
    token.kind === "doc"
      ? validNumbers.has(token.number)
      : token.kind === "session"
        ? validSessionRefs.has(token.ref)
        : validOperationalRefs.has(token.ref);

  const toCitationLinkNode = (token: ParsedCitationToken): MdNode => {
    if (token.kind === "doc") {
      return {
        type: "link",
        // Hash URLs survive react-markdown's URL sanitizer; the renderer below
        // replaces them with buttons, so citation clicks never navigate.
        url: `#citation-${token.number}`,
        title: null,
        children: [{ type: "text", value: token.number }],
        data: { hProperties: { "data-citation": token.number } },
      };
    }
    if (token.kind === "session") {
      return {
        type: "link",
        url: `#session-citation-${token.ref}`,
        title: null,
        children: [{ type: "text", value: token.ref }],
        data: { hProperties: { "data-session-citation": token.ref } },
      };
    }
    return {
      type: "link",
      url: `#operational-citation-${token.ref}`,
      title: null,
      children: [{ type: "text", value: token.ref }],
      data: { hProperties: { "data-operational-citation": token.ref } },
    };
  };

  return () => {
    const visit = (node: MdNode) => {
      if (
        node.type === "link"
        || node.type === "code"
        || node.type === "inlineCode"
        || node.type === "math"
        || node.type === "inlineMath"
      ) {
        return;
      }
      if (!node.children) return;
      node.children = node.children.flatMap((child) => {
        if (child.type !== "text" || typeof child.value !== "string") {
          visit(child);
          return [child];
        }

        const brackets = parseCitationBrackets(child.value);
        if (brackets.length === 0) return [child];

        const parts: MdNode[] = [];
        let last = 0;
        for (const bracket of brackets) {
          const hasNonDocToken = bracket.tokens.some(
            (token) => token.kind === "session" || token.kind === "operational",
          );
          // A bracketed reference is only interactive when the backend supplied
          // traceable metadata for that exact reference. For purely numeric
          // brackets (`[1]`, `[1, 2]`), require every number to be valid so prose
          // intervals like `[1, 100]` stay plain text.
          if (!hasNonDocToken) {
            if (!bracket.tokens.every(isTokenValid)) continue;
            if (bracket.start > last) {
              parts.push({
                type: "text",
                value: child.value.slice(last, bracket.start),
              });
            }
            for (const token of bracket.tokens) {
              parts.push(toCitationLinkNode(token));
            }
            last = bracket.end;
            continue;
          }

          if (!bracket.tokens.some(isTokenValid)) continue;
          if (bracket.start > last) {
            parts.push({
              type: "text",
              value: child.value.slice(last, bracket.start),
            });
          }
          for (const token of bracket.tokens) {
            if (isTokenValid(token)) {
              parts.push(toCitationLinkNode(token));
            } else {
              const rawRef = token.kind === "doc" ? token.number : token.ref;
              parts.push({ type: "text", value: ` [${rawRef}]` });
            }
          }
          last = bracket.end;
        }
        if (!parts.length) return [child];
        if (last < child.value.length) {
          parts.push({ type: "text", value: child.value.slice(last) });
        }
        return parts;
      });
    };
    return visit;
  };
}

/**
 * 知识库与模型输出常把百分号写成 `5.2%`，而 TeX 会把裸 `%` 当作注释起点。
 * 在 rehype-katex 消费数学 HAST 前补全转义，避免改写普通 Markdown、URL 或代码块。
 */
function rehypeMathLiteralPercent() {
  return (tree: HastNode) => {
    const escapeLiteralPercents = (value: string) => {
      let escaped = "";
      for (let index = 0; index < value.length; index++) {
        const character = value[index];
        if (character !== "%") {
          escaped += character;
          continue;
        }

        let precedingBackslashes = 0;
        for (let cursor = index - 1; cursor >= 0 && value[cursor] === "\\"; cursor--) {
          precedingBackslashes++;
        }
        escaped += precedingBackslashes % 2 === 0 ? "\\%" : "%";
      }
      return escaped;
    };

    const escapeText = (node: HastNode) => {
      if (node.type === "text" && typeof node.value === "string") {
        node.value = escapeLiteralPercents(node.value);
      }
      node.children?.forEach(escapeText);
    };
    const visit = (node: HastNode) => {
      const rawClassName = node.properties?.className;
      const classNames = Array.isArray(rawClassName)
        ? rawClassName.filter((value): value is string => typeof value === "string")
        : typeof rawClassName === "string"
          ? rawClassName.split(/\s+/)
          : [];
      if (classNames.some((name) => name === "math-inline" || name === "math-display")) {
        node.children?.forEach(escapeText);
        return;
      }
      node.children?.forEach(visit);
    };
    visit(tree);
  };
}

function MdImage(props: React.ImgHTMLAttributes<HTMLImageElement>) {
  const t = useTranslations("Markdown");
  const [broken, setBroken] = React.useState(false);
  const src = typeof props.src === "string" ? props.src : "";
  const external = /^(https?:|data:|blob:)/.test(src);
  if (broken || !external) {
    return (
      <span className="my-1 inline-flex max-w-full items-center gap-1.5 rounded-md border border-dashed bg-muted/40 px-2 py-1 text-xs text-muted-foreground">
        {t("imageUnavailable", { alt: props.alt ?? "" })}
      </span>
    );
  }
  // eslint-disable-next-line @next/next/no-img-element
  return (
    <img
      {...props}
      alt={props.alt ?? t("image")}
      onError={() => setBroken(true)}
      className="my-2 max-h-80 max-w-full rounded-md border"
    />
  );
}

export const MarkdownContent = React.memo(function MarkdownContent({
  content,
  citations,
  sessionCitations,
  onCitationClick,
  onSessionCitationClick,
  streaming = false,
}: {
  content: string;
  citations?: Citation[];
  sessionCitations?: SessionCitation[];
  onCitationClick?: (citation: Citation) => void;
  onSessionCitationClick?: (citation: SessionCitation) => void;
  streaming?: boolean;
}) {
  const t = useTranslations("Markdown");
  const citationByNumber = React.useMemo(() => {
    return new Map(
      (citations ?? [])
        .filter(
          (citation) =>
            citation.kind !== "external"
            && citation.kind !== "operational"
            && citation.provenance !== "operational_live"
            && Number.isInteger(citation.n)
            && citation.n > 0
            && Boolean(citation.chunk_id && citation.source_id),
        )
        .map((citation) => [String(citation.n), citation]),
    );
  }, [citations]);

  const operationalCitationByRef = React.useMemo(() => {
    const map = new Map<string, Citation>();
    for (const citation of citations ?? []) {
      const isOperational =
        citation.kind === "operational"
        || citation.provenance === "operational_live"
        || (typeof citation.ref === "string" && /^R[1-9]\d*$/i.test(citation.ref.trim()));
      if (!isOperational) continue;
      const rawRef = citation.ref?.trim().toUpperCase() || `R${citation.n}`;
      if (/^R[1-9]\d*$/.test(rawRef)) {
        map.set(rawRef, citation);
      }
    }
    return map;
  }, [citations]);

  const sessionCitationByRef = React.useMemo(() => {
    return new Map(
      (sessionCitations ?? [])
        .filter((item) => /^S[1-9]\d*$/.test(item.ref))
        .map((item) => [item.ref, item]),
    );
  }, [sessionCitations]);

  const citationPlugin = React.useMemo(
    () =>
      remarkCitationLinks(
        new Set(citationByNumber.keys()),
        new Set(sessionCitationByRef.keys()),
        new Set(operationalCitationByRef.keys()),
      ),
    [citationByNumber, sessionCitationByRef, operationalCitationByRef],
  );

  return (
    <div
      className={cn("answer-prose text-foreground", streaming && "answer-prose--streaming")}
      aria-busy={streaming || undefined}
    >
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath, citationPlugin]}
        rehypePlugins={[
          rehypeMathLiteralPercent,
          [
            rehypeKatex,
            {
              trust: false,
              throwOnError: false,
              strict: "warn",
              maxSize: 100,
              maxExpand: 1000,
            },
          ],
        ]}
        components={{
          img: MdImage,
          a: ({ href, children, ...props }) => {
            const citationMatch = href?.match(/^#citation-(\d+)$/);
            if (citationMatch) {
              const n = citationMatch[1];
              const citation = citationByNumber.get(n);
              return (
                <button
                  type="button"
                  disabled={!citation}
                  onClick={(event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    if (citation) onCitationClick?.(citation);
                  }}
                  className={cn(
                    "relative -top-px mx-0.5 inline-flex size-[18px] items-center justify-center rounded-full bg-muted font-mono text-[10px] font-semibold leading-none tabular-nums text-muted-foreground no-underline outline-none transition-colors align-baseline focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-1",
                    citation
                      ? "cursor-pointer hover:bg-muted-foreground/20 hover:text-foreground"
                      : "cursor-default opacity-60",
                  )}
                  aria-label={citation ? t("openSource", { number: n }) : t("source", { number: n })}
                  title={citation?.heading || t("source", { number: n })}
                >
                  {children}
                </button>
              );
            }

            const sessionMatch = href?.match(/^#session-citation-(S[1-9]\d*)$/);
            if (sessionMatch) {
              const ref = sessionMatch[1];
              const sessionItem = sessionCitationByRef.get(ref);
              const firstTurn = sessionItem?.turns.find((turn) => Boolean(turn.excerpt));
              const tooltipText = sessionItem
                ? firstTurn?.excerpt
                  ? `[${ref}] ${firstTurn.excerpt}`
                  : t("sessionSource", { ref })
                : t("sessionSource", { ref });
              const interactive = Boolean(sessionItem && onSessionCitationClick);
              return (
                <button
                  type="button"
                  disabled={!interactive}
                  onClick={(event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    if (sessionItem) onSessionCitationClick?.(sessionItem);
                  }}
                  className={cn(
                    "relative -top-px mx-0.5 inline-flex h-[18px] min-w-[22px] items-center justify-center rounded-md border px-1 font-mono text-[10px] font-semibold leading-none tabular-nums no-underline outline-none transition-colors align-baseline focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-1",
                    sessionCitationPillClasses(
                      sessionItem?.epistemicStatus ?? "FACT",
                      interactive,
                    ),
                  )}
                  aria-label={
                    interactive
                      ? t("openSessionSource", { ref })
                      : t("sessionSource", { ref })
                  }
                  title={tooltipText}
                >
                  {children}
                </button>
              );
            }

            const operationalMatch = href?.match(/^#operational-citation-(R[1-9]\d*)$/);
            if (operationalMatch) {
              const ref = operationalMatch[1];
              const operationalItem = operationalCitationByRef.get(ref);
              const detailText = [
                operationalItem?.tool,
                operationalItem?.summary || operationalItem?.snippet,
              ]
                .filter(Boolean)
                .join(" — ");
              const tooltipText = detailText
                ? `[${ref}] ${detailText}`
                : t("operationalSource", { ref });
              return (
                <button
                  type="button"
                  onClick={(event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    if (operationalItem) onCitationClick?.(operationalItem);
                  }}
                  className="relative -top-px mx-0.5 inline-flex h-[18px] min-w-[22px] cursor-pointer items-center justify-center rounded-md border border-indigo-600/35 bg-indigo-500/12 px-1 font-mono text-[10px] font-semibold leading-none tabular-nums text-indigo-800 no-underline outline-none transition-colors align-baseline hover:bg-indigo-500/20 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-1 dark:border-indigo-400/35 dark:bg-indigo-400/15 dark:text-indigo-200"
                  aria-label={t("operationalSource", { ref })}
                  title={tooltipText}
                >
                  {children}
                </button>
              );
            }

            return (
              <a href={href} target="_blank" rel="noopener noreferrer" {...props}>
                {children}
              </a>
            );
          },
        }}
      >
        {normalizeExplicitMathDelimiters(content)}
      </ReactMarkdown>
    </div>
  );
});

/**
 * 大文档分块渲染：把整份内容切成若干块，每块独立 `MarkdownContent`，块容器加
 * `content-visibility:auto`（见 globals.css `.md-block`），让浏览器跳过屏幕外块的
 * 布局/绘制。解析与 DOM 都摊成块，避免一次性渲染超大文档导致的卡顿/冻结。
 *
 * 仅用于「解析内容」这类无引用（citations）的长文本；答案流仍走 `MarkdownContent`。
 * 内容较短时（单块）直接渲染，不引入额外包裹。
 */
export const ChunkedMarkdown = React.memo(function ChunkedMarkdown({
  content,
}: {
  content: string;
}) {
  const blocks = React.useMemo(() => splitMarkdownBlocks(content), [content]);
  if (blocks.length <= 1) {
    return <MarkdownContent content={content} />;
  }
  return (
    <>
      {blocks.map((block, index) => (
        // 索引作 key 安全：blocks 由 content 纯函数派生，同一 content 顺序稳定。
        <div key={index} className="md-block">
          <MarkdownContent content={block} />
        </div>
      ))}
    </>
  );
});

/**
 * 大文档原始文本分块渲染：与 `ChunkedMarkdown` 同一套切块 + `.md-block` 策略，
 * 但不走 Markdown 解析，块内为纯文本 `<pre>`。用于详情面板「原始 Markdown」
 * 模式，避免单块超长 `pre-wrap` 在面板拖宽时全量换行重排。
 *
 * 短文本（单块）直接渲染，不引入额外包裹；答案流 / 预览模式不受影响。
 */
export const ChunkedRawText = React.memo(function ChunkedRawText({
  content,
}: {
  content: string;
}) {
  const blocks = React.useMemo(() => splitMarkdownBlocks(content), [content]);
  // 与改前 TextBody raw 的 `<pre>` 字号/换行一致；m-0 避免多块相邻时浏览器默认 pre 外边距叠出缝隙。
  const textClassName =
    "m-0 whitespace-pre-wrap break-words font-mono text-xs leading-relaxed";

  if (blocks.length <= 1) {
    return <pre className={textClassName}>{content}</pre>;
  }
  return (
    <>
      {blocks.map((block, index) => (
        // 索引作 key 安全：blocks 由 content 纯函数派生，同一 content 顺序稳定。
        <div key={index} className="md-block">
          <pre className={textClassName}>{block}</pre>
        </div>
      ))}
    </>
  );
});
