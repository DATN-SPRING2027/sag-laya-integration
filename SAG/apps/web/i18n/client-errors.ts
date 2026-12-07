import type { AppLocale } from "./config";
import { readClientLocale } from "./client";

interface ClientErrorValues {
  event?: string;
  status?: number;
  heading?: string;
  index?: number;
  label?: string;
}

type ClientErrorCatalog = Record<
  string,
  string | ((values: ClientErrorValues) => string)
>;

const enMessages = {
  invalidSearchStream: "The search service returned an unreadable data stream",
  searchPrepareTimeout: "Search preparation timed out. Try again.",
  searchIdleTimeout: "The search stream stopped responding. Try again.",
  cancelled: "Request cancelled",
  network: "Network error. Try again shortly.",
  searchFailed: "Search failed",
  invalidResult: "The search result event order or format is invalid",
  summaryBeforeResult: "A search summary arrived before the search result",
  invalidSummaryDelta: "The search summary update format is invalid",
  invalidCompleted: "The search completion event order or format is invalid",
  unknownSearchEvent: ({ event }: ClientErrorValues) =>
    `Unknown search stream event: ${event || "(empty)"}`,
  searchIncomplete: "The search connection ended early. Try again.",
  requestTimeout: "The request timed out. Check your connection and try again.",
  octxExportStartBusy: "The export check is temporarily busy. Try again shortly.",
  requestFailed: "Request failed",
  uploadFailed: "Upload failed",
  uploadNetwork: "A network error interrupted the upload",
  newConversation: "New conversation",
  missingSource: "The knowledge node is missing its source context",
  conversationBusy:
    "An answer is already being generated. Wait for it to finish or stop it first.",
  historyLoadFailed: "Failed to load conversation",
  queryOrAttachmentRequired: "Provide a question or at least one attachment",
  conversationCreateFailed: "Failed to create conversation",
  connectionInterrupted: "Connection interrupted",
  userRejected: "User rejected the action",
  messageMissing: "Message not found",
  originalQuestionMissing: "Original question not found",
  conversationNotCreated: "The conversation has not been created yet",
  deleteMessageUnsupported:
    "The current connection does not support deleting messages",
  threadAlreadyBound:
    "The conversation is already bound to another runtime session",
  tool: "Tool",
  toolFailed: "Tool execution failed",
  stopped: "Stopped",
  generationFailed: "Generation failed",
  approvalExpired: "This tool approval is no longer valid",
  approvalFailed: "Failed to process tool approval",
  sessionMissing: ({ event }: ClientErrorValues) =>
    `Conversation runtime session not found: ${event || "-"}`,
  unreadableAgentEvent: "The server returned an unreadable Agent event",
  agentEventNotObject: "The Agent event must be an object",
  agentEventMissingFields: "The Agent event is missing required fields",
  agentEventTypeMismatch:
    "The SSE event name does not match the Agent event type",
  eventAfterTerminal: "An extra event arrived after the terminal event",
  missingTerminalEvent:
    "The connection ended before an Agent terminal event arrived",
  petThinking: "Thinking through the next step",
  petSearching: "Searching the knowledge pack",
  petWorking: "Using tools",
  petAnswering: "Composing the answer",
  petComplete: "Answer complete. Take a look.",
  petFailed: "That did not finish successfully",
  citationSection: ({ heading }: ClientErrorValues) =>
    `Section: ${heading || "-"}`,
  externalSource: ({ index }: ClientErrorValues) =>
    `External source ${index ?? "-"}`,
  knowledgeSource: ({ index }: ClientErrorValues) =>
    `Knowledge source ${index ?? "-"}`,
  operationalSource: ({ label }: ClientErrorValues) =>
    `Live operational source ${label || "-"}`,
  askEntity: ({ label }: ClientErrorValues) =>
    `Organize the key facts, related events, and timeline around “${label || "-"}”, citing the supporting knowledge sources.`,
  askEvent: ({ label }: ClientErrorValues) =>
    `Explain the background, key entities, and later relationships of “${label || "-"}”, citing the supporting knowledge sources.`,
  serverNotFound: "The requested resource was not found",
  serverConflict: "This action conflicts with the current resource state",
  serverInvalidRequest: "The request is invalid. Check it and try again.",
  serverUnauthorized: "Your session has expired. Sign in again.",
  serverForbidden: "You do not have permission to perform this action",
  serverConfiguration:
    "The service is not fully configured. Complete the required settings first.",
  serverUpstream:
    "An upstream service failed to process the request. Try again shortly.",
  serverUnavailable:
    "The service is temporarily unavailable. Try again shortly.",
  serverUnexpected:
    "The service encountered an unexpected error. Try again shortly.",
  serverRequestFailed:
    "The request could not be processed. Try again shortly.",
} as const;

export type ClientErrorKey = keyof typeof enMessages;

const viMessages: Record<
  ClientErrorKey,
  string | ((values: ClientErrorValues) => string)
> = {
  invalidSearchStream: "Dịch vụ tìm kiếm trả về luồng dữ liệu không đọc được",
  searchPrepareTimeout: "Chuẩn bị tìm kiếm quá thời gian chờ. Vui lòng thử lại.",
  searchIdleTimeout: "Luồng tìm kiếm ngừng phản hồi. Vui lòng thử lại.",
  cancelled: "Đã hủy yêu cầu",
  network: "Lỗi kết nối mạng. Vui lòng thử lại sau.",
  searchFailed: "Tìm kiếm thất bại",
  invalidResult: "Thứ tự hoặc định dạng sự kiện kết quả tìm kiếm không hợp lệ",
  summaryBeforeResult: "Tóm tắt tìm kiếm đến trước kết quả tìm kiếm",
  invalidSummaryDelta: "Định dạng cập nhật tóm tắt tìm kiếm không hợp lệ",
  invalidCompleted: "Thứ tự hoặc định dạng sự kiện hoàn tất tìm kiếm không hợp lệ",
  unknownSearchEvent: ({ event }: ClientErrorValues) =>
    `Sự kiện luồng tìm kiếm không xác định: ${event || "(trống)"}`,
  searchIncomplete: "Kết nối tìm kiếm kết thúc sớm. Vui lòng thử lại.",
  requestTimeout: "Yêu cầu quá thời gian chờ. Kiểm tra kết nối và thử lại.",
  octxExportStartBusy: "Tiến trình kiểm tra xuất đang bận. Vui lòng thử lại sau.",
  requestFailed: "Yêu cầu thất bại",
  uploadFailed: "Tải tệp lên thất bại",
  uploadNetwork: "Lỗi mạng đã làm gián đoạn quá trình tải lên",
  newConversation: "Cuộc trò chuyện mới",
  missingSource: "Nút tri thức bị thiếu ngữ cảnh nguồn",
  conversationBusy:
    "Đang tạo câu trả lời. Vui lòng chờ hoàn tất hoặc dừng lại trước.",
  historyLoadFailed: "Không thể tải lịch sử cuộc trò chuyện",
  queryOrAttachmentRequired: "Vui lòng nhập câu hỏi hoặc đính kèm ít nhất một tệp",
  conversationCreateFailed: "Không thể tạo cuộc trò chuyện",
  connectionInterrupted: "Kết nối bị gián đoạn",
  userRejected: "Người dùng đã từ chối thao tác",
  messageMissing: "Không tìm thấy tin nhắn",
  originalQuestionMissing: "Không tìm thấy câu hỏi gốc",
  conversationNotCreated: "Cuộc trò chuyện chưa được tạo",
  deleteMessageUnsupported: "Kết nối hiện tại không hỗ trợ xóa tin nhắn",
  threadAlreadyBound:
    "Cuộc trò chuyện đã được gắn với một phiên thực thi khác",
  tool: "Công cụ",
  toolFailed: "Thực thi công cụ thất bại",
  stopped: "Đã dừng",
  generationFailed: "Tạo câu trả lời thất bại",
  approvalExpired: "Yêu cầu phê duyệt công cụ này không còn hiệu lực",
  approvalFailed: "Không thể xử lý phê duyệt công cụ",
  sessionMissing: ({ event }: ClientErrorValues) =>
    `Không tìm thấy phiên thực thi hội thoại: ${event || "-"}`,
  unreadableAgentEvent: "Máy chủ trả về sự kiện Agent không đọc được",
  agentEventNotObject: "Sự kiện Agent phải là một đối tượng",
  agentEventMissingFields: "Sự kiện Agent thiếu trường bắt buộc",
  agentEventTypeMismatch: "Tên sự kiện SSE không khớp với loại sự kiện Agent",
  eventAfterTerminal: "Nhận thêm sự kiện sau sự kiện kết thúc",
  missingTerminalEvent: "Kết nối đóng trước khi nhận sự kiện kết thúc từ Agent",
  petThinking: "Đang suy luận bước tiếp theo",
  petSearching: "Đang tra cứu kho tri thức",
  petWorking: "Đang sử dụng công cụ",
  petAnswering: "Đang soạn câu trả lời",
  petComplete: "Đã hoàn tất câu trả lời.",
  petFailed: "Thao tác chưa hoàn tất thành công",
  citationSection: ({ heading }: ClientErrorValues) =>
    `Mục: ${heading || "-"}`,
  externalSource: ({ index }: ClientErrorValues) =>
    `Nguồn bên ngoài ${index ?? "-"}`,
  knowledgeSource: ({ index }: ClientErrorValues) =>
    `Nguồn tri thức ${index ?? "-"}`,
  operationalSource: ({ label }: ClientErrorValues) =>
    `Nguồn vận hành trực tiếp ${label || "-"}`,
  askEntity: ({ label }: ClientErrorValues) =>
    `Hãy tổng hợp các sự kiện chính, thông tin liên quan và dòng thời gian xoay quanh “${label || "-"}”, kèm trích dẫn nguồn tri thức hỗ trợ.`,
  askEvent: ({ label }: ClientErrorValues) =>
    `Hãy giải thích bối cảnh, các thực thể chính và các mối liên hệ tiếp theo của “${label || "-"}”, kèm trích dẫn nguồn tri thức hỗ trợ.`,
  serverNotFound: "Không tìm thấy tài nguyên được yêu cầu",
  serverConflict: "Thao tác xung đột với trạng thái tài nguyên hiện tại",
  serverInvalidRequest: "Yêu cầu không hợp lệ. Vui lòng kiểm tra và thử lại.",
  serverUnauthorized: "Phiên đăng nhập đã hết hạn. Vui lòng đăng nhập lại.",
  serverForbidden: "Bạn không có quyền thực hiện thao tác này",
  serverConfiguration:
    "Dịch vụ chưa được cấu hình đầy đủ. Vui lòng hoàn tất thiết lập cần thiết trước.",
  serverUpstream:
    "Dịch vụ thượng nguồn không xử lý được yêu cầu. Vui lòng thử lại sau.",
  serverUnavailable: "Dịch vụ tạm thời không khả dụng. Vui lòng thử lại sau.",
  serverUnexpected: "Dịch vụ gặp lỗi không mong muốn. Vui lòng thử lại sau.",
  serverRequestFailed: "Không thể xử lý yêu cầu. Vui lòng thử lại sau.",
};

const localizedMessages: Record<AppLocale, ClientErrorCatalog> = {
  "en-US": enMessages,
  "vi-VN": viMessages,
};

export function clientErrorMessage(
  key: ClientErrorKey,
  values: ClientErrorValues = {},
  locale = readClientLocale(),
): string {
  const catalog = localizedMessages[locale] ?? localizedMessages["en-US"];
  const message = catalog[key];
  return typeof message === "function" ? message(values) : message;
}

const STRUCTURED_ERROR_CODE_MAP: Readonly<Record<string, ClientErrorKey>> = {
  not_found: "serverNotFound",
  resource_not_found: "serverNotFound",
  conflict: "serverConflict",
  unauthorized: "serverUnauthorized",
  token_expired: "serverUnauthorized",
  forbidden: "serverForbidden",
  permission_denied: "serverForbidden",
  configuration_error: "serverConfiguration",
  model_not_configured: "serverConfiguration",
  upstream_error: "serverUpstream",
  bad_gateway: "serverUpstream",
  service_unavailable: "serverUnavailable",
  rate_limited: "serverUnavailable",
  timeout: "serverUnavailable",
  validation_error: "serverInvalidRequest",
  invalid_request: "serverInvalidRequest",
  internal_error: "serverUnexpected",
};

function resolveStructuredErrorKey(
  code: string | undefined,
  status: number,
): ClientErrorKey {
  const normalizedCode = (code ?? "").trim().toLowerCase();
  const exact = STRUCTURED_ERROR_CODE_MAP[normalizedCode];
  if (exact) return exact;

  if (normalizedCode.includes("not_found") || status === 404) return "serverNotFound";
  if (normalizedCode.includes("conflict") || status === 409) return "serverConflict";
  if (normalizedCode.includes("unauthorized") || status === 401) return "serverUnauthorized";
  if (normalizedCode.includes("forbidden") || status === 403) return "serverForbidden";
  if (normalizedCode.includes("configuration")) return "serverConfiguration";
  if (normalizedCode.includes("upstream") || status === 502) return "serverUpstream";
  if (
    normalizedCode.includes("unavailable")
    || normalizedCode.includes("timeout")
    || status === 429
    || status === 503
    || status === 504
  ) {
    return "serverUnavailable";
  }
  if (
    normalizedCode.includes("validation")
    || normalizedCode.startsWith("invalid_")
    || status === 400
    || status === 422
  ) {
    return "serverInvalidRequest";
  }
  if (status >= 500) return "serverUnexpected";
  return "serverRequestFailed";
}

function isPredominantlyHan(message: string): boolean {
  // Ignore quoted filenames or entity literals so actionable English/Vietnamese
  // messages mentioning a CJK filename (e.g. `'报告.pdf'`) are never overwritten.
  const withoutQuotedLiterals = message.replace(/['"`“”][^'"`“”\n]{1,120}['"`“”]/g, " ");
  const hanMatches = withoutQuotedLiterals.match(/\p{Script=Han}/gu);
  if (!hanMatches || hanMatches.length < 2) return false;
  const letterMatches = withoutQuotedLiterals.match(/\p{L}/gu);
  const totalLetters = letterMatches ? letterMatches.length : hanMatches.length;
  return hanMatches.length / Math.max(1, totalLetters) >= 0.4;
}

/**
 * Map empty or legacy untranslated Chinese API messages using machine-readable
 * structured error codes and HTTP status, while preserving actionable
 * localized backend errors (including ones that cite CJK filenames or entities).
 */
export function serverErrorMessage(
  code: string | undefined,
  message: string,
  status = 0,
  locale = readClientLocale(),
): string {
  const trimmed = (message ?? "").trim();
  if (!trimmed) {
    return clientErrorMessage(resolveStructuredErrorKey(code, status), {}, locale);
  }
  if (!["en-US", "vi-VN"].includes(locale) || !isPredominantlyHan(trimmed)) {
    return message;
  }
  return clientErrorMessage(resolveStructuredErrorKey(code, status), {}, locale);
}
