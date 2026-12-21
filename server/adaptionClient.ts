import crypto from 'crypto';
import type {
  AdaptionAnalysisSections,
  AdaptionContextSnapshot,
  AdaptionProvenance,
  AdaptionRequestLogEntry,
  AdaptionStatusSnapshot,
  AdaptionTokenUsage,
  AdaptionValidationReport,
  AdaptionValidationWarning,
  AdaptionWildfireContext,
} from '../src/types/adaption.ts';
import {
  findUnnegatedSentenceMatch,
  isNegatedPrefix,
  parseNumericToken,
} from './groundingUtils.ts';

export const OFFICIAL_ADAPTION_ENDPOINT = 'https://api.prod.adaptionlabs.ai/api/v1/responses';
export const DEFAULT_ADAPTION_MODEL = 'qwen3.5-397b';

const ADAPTER_VERSION = '1.1.0';
const DEFAULT_TIMEOUT_MS = 60000;

export type AdaptionErrorCode =
  | 'ADAPTION_NOT_CONFIGURED'
  | 'ADAPTION_AUTH_FAILED'
  | 'ADAPTION_INVALID_MODEL'
  | 'ADAPTION_RATE_LIMITED'
  | 'ADAPTION_HTTP_ERROR'
  | 'ADAPTION_TIMEOUT'
  | 'ADAPTION_INVALID_RESPONSE'
  | 'ADAPTION_NETWORK_ERROR';

class AdaptionUpstreamError extends Error {
  readonly code: AdaptionErrorCode;
  readonly httpStatus: number | null;

  constructor(code: AdaptionErrorCode, message: string, httpStatus: number | null = null) {
    super(message);
    this.name = 'AdaptionUpstreamError';
    this.code = code;
    this.httpStatus = httpStatus;
  }
}

interface ValidatedEndpoint {
  ok: boolean;
  url: string | null;
  host: string | null;
  reason: string | null;
}

function isDisallowedHostname(hostname: string): boolean {
  const lower = hostname.toLowerCase();
  if (lower === '169.254.169.254' || lower === 'metadata.google.internal') return true;
  if (lower === '0.0.0.0' || lower === '::1' || lower === 'localhost' || lower === '127.0.0.1') {
    return process.env.ADAPTION_AI_ALLOW_LOCALHOST !== 'true';
  }
  // Block private IPv4 ranges for outbound safety
  if (/^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|169\.254\.)/.test(lower)) {
    return process.env.ADAPTION_AI_ALLOW_LOCALHOST !== 'true';
  }
  return false;
}

function resolveRawEndpoint(): string {
  const envEndpoint = (process.env.ADAPTION_AI_ENDPOINT ?? '').trim();
  return envEndpoint || OFFICIAL_ADAPTION_ENDPOINT;
}

function resolveApiKey(): string {
  return (process.env.ADAPTION_API_KEY ?? process.env.ADAPTION_AI_API_KEY ?? '').trim();
}

function isValidApiKey(apiKey: string): boolean {
  return (
    apiKey.length >= 8 &&
    apiKey !== 'MY_ADAPTION_API_KEY' &&
    apiKey !== 'MY_ADAPTION_AI_API_KEY'
  );
}

function resolveConfiguredModel(): string {
  return (process.env.ADAPTION_AI_MODEL ?? '').trim() || DEFAULT_ADAPTION_MODEL;
}

function validateEndpointUrl(raw: string | undefined): ValidatedEndpoint {
  const trimmed = (raw ?? '').trim();
  if (!trimmed) {
    return { ok: false, url: null, host: null, reason: 'Adaption AI endpoint URL is empty.' };
  }
  try {
    const parsed = new URL(trimmed);
    const allowHttp =
      parsed.protocol === 'http:' && process.env.ADAPTION_AI_ALLOW_LOCALHOST === 'true';
    if (parsed.protocol !== 'https:' && !allowHttp) {
      return {
        ok: false,
        url: null,
        host: parsed.host,
        reason: 'ADAPTION_AI_ENDPOINT must use HTTPS.',
      };
    }
    if (isDisallowedHostname(parsed.hostname)) {
      return {
        ok: false,
        url: null,
        host: parsed.host,
        reason: 'ADAPTION_AI_ENDPOINT host is blocked by outbound network policy.',
      };
    }
    return { ok: true, url: parsed.toString(), host: parsed.host, reason: null };
  } catch {
    return { ok: false, url: null, host: null, reason: 'ADAPTION_AI_ENDPOINT is not a valid URL.' };
  }
}

function getTimeoutMs(): number {
  const parsed = Number(process.env.ADAPTION_AI_TIMEOUT_MS);
  if (Number.isFinite(parsed) && parsed >= 2000 && parsed <= 300000) {
    return Math.round(parsed);
  }
  return DEFAULT_TIMEOUT_MS;
}

export function getAdaptionStatus(): AdaptionStatusSnapshot {
  const rawEndpoint = resolveRawEndpoint();
  const endpointCheck = validateEndpointUrl(rawEndpoint);
  const apiKey = resolveApiKey();
  const hasApiKey = isValidApiKey(apiKey);
  const configuredModelEnv = resolveConfiguredModel();
  const configured = endpointCheck.ok && hasApiKey;

  let statusNote = '';
  if (configured) {
    statusNote =
      `Server-side Adaption Responses API credentials detected (${endpointCheck.host}, model ${configuredModelEnv}). Requests execute strictly through the Express backend.`;
  } else if (!endpointCheck.ok) {
    statusNote = endpointCheck.reason ?? 'Invalid Adaption AI endpoint configuration.';
  } else {
    statusNote =
      'ADAPTION_API_KEY is not configured in server environment variables. Deterministic fallback remains available.';
  }

  return {
    configured,
    hasEndpoint: Boolean(rawEndpoint),
    hasApiKey,
    endpointValid: endpointCheck.ok,
    endpointHost: endpointCheck.host,
    endpointValidationMessage: endpointCheck.ok ? null : endpointCheck.reason,
    configuredModelEnv,
    timeoutMs: getTimeoutMs(),
    adapterVersion: ADAPTER_VERSION,
    statusNote,
  };
}

function sha256Prefix(payload: unknown): string {
  return crypto
    .createHash('sha256')
    .update(JSON.stringify(payload))
    .digest('hex')
    .slice(0, 12);
}

function compassLabel(deg: number): string {
  const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  return dirs[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
}

export const MAX_SECTION_STRING_CHARS = 8000;
export const MAX_ARRAY_ITEM_CHARS = 2000;
export const MAX_ARRAY_ITEMS = 12;
const MAX_RAW_OUTPUT_PREVIEW_CHARS = 24000;

function asString(v: unknown, maxLen = MAX_SECTION_STRING_CHARS): string {
  return typeof v === 'string' && v.trim().length > 0 ? v.trim().slice(0, maxLen) : '';
}

function truncatePreservingBoundary(
  value: string,
  maxLen: number
): { text: string; truncated: boolean } {
  const trimmed = value.trim();
  if (trimmed.length <= maxLen) {
    return { text: trimmed, truncated: false };
  }
  const reserveSuffix = ' [TRUNCATED]';
  const budget = Math.max(1, maxLen - reserveSuffix.length);
  const windowText = trimmed.slice(0, budget);
  const minBoundary = Math.floor(budget * 0.7);
  // Prefer ending at a complete sentence boundary before falling back to whitespace
  const sentenceEnd = Math.max(
    windowText.lastIndexOf('. '),
    windowText.lastIndexOf('! '),
    windowText.lastIndexOf('? '),
    windowText.lastIndexOf('.\n')
  );
  if (sentenceEnd >= minBoundary) {
    return {
      text: `${windowText.slice(0, sentenceEnd + 1).trimEnd()}${reserveSuffix}`,
      truncated: true,
    };
  }
  const wordEnd = Math.max(windowText.lastIndexOf(' '), windowText.lastIndexOf('\n'));
  const cut = wordEnd >= minBoundary ? wordEnd : budget;
  return {
    text: `${windowText.slice(0, cut).trimEnd()}${reserveSuffix}`,
    truncated: true,
  };
}

function asTrackedString(
  v: unknown,
  section: keyof AdaptionAnalysisSections,
  maxLen: number,
  warnings: AdaptionValidationWarning[]
): string {
  if (typeof v !== 'string' || v.trim().length === 0) return '';
  const { text, truncated } = truncatePreservingBoundary(v, maxLen);
  if (truncated) {
    warnings.push({
      code: 'RESPONSE_TRUNCATED',
      section,
      severity: 'warning',
      message: `${section} exceeded ${maxLen} characters (${v.trim().length} received) and was truncated at a clean boundary.`,
      expected: `<= ${maxLen} chars`,
      observed: `${v.trim().length} chars`,
    });
  }
  return text;
}

function asTrackedStringArray(
  v: unknown,
  section: keyof AdaptionAnalysisSections,
  warnings: AdaptionValidationWarning[],
  maxItems = MAX_ARRAY_ITEMS,
  maxItemChars = MAX_ARRAY_ITEM_CHARS
): string[] | null {
  if (!Array.isArray(v)) return null;
  const nonEmpty = v
    .filter((item): item is string => typeof item === 'string' && item.trim().length > 0)
    .map((s) => s.trim());
  if (nonEmpty.length === 0) return null;

  if (nonEmpty.length > maxItems) {
    warnings.push({
      code: 'RESPONSE_TRUNCATED',
      section,
      severity: 'warning',
      message: `${section} returned ${nonEmpty.length} items; only the first ${maxItems} were retained.`,
      expected: `<= ${maxItems} items`,
      observed: `${nonEmpty.length} items`,
    });
  }

  let itemTruncatedCount = 0;
  const cleaned = nonEmpty.slice(0, maxItems).map((item) => {
    const res = truncatePreservingBoundary(item, maxItemChars);
    if (res.truncated) itemTruncatedCount++;
    return res.text;
  });

  if (itemTruncatedCount > 0) {
    warnings.push({
      code: 'RESPONSE_TRUNCATED',
      section,
      severity: 'warning',
      message: `${itemTruncatedCount} item(s) in ${section} exceeded ${maxItemChars} characters and were truncated at a clean boundary.`,
      expected: `<= ${maxItemChars} chars/item`,
      observed: `${itemTruncatedCount} truncated`,
    });
  }
  return cleaned;
}

/**
 * Safely scans balanced JSON objects respecting string literals and backslash
 * escapes. Never uses fragile nested-brace regexes.
 */
function findBalancedJsonObjects(text: string): string[] {
  const candidates: string[] = [];
  let depth = 0;
  let start = -1;
  let inString = false;
  let escaped = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }

    if (ch === '"') {
      inString = true;
      continue;
    }
    if (ch === '{') {
      if (depth === 0) start = i;
      depth++;
    } else if (ch === '}') {
      if (depth > 0) {
        depth--;
        if (depth === 0 && start !== -1) {
          candidates.push(text.slice(start, i + 1));
          start = -1;
        }
      }
    }
  }
  return candidates;
}

function tryParseJsonObject(text: string): Record<string, unknown> | null {
  try {
    const decoded = JSON.parse(text) as unknown;
    if (decoded && typeof decoded === 'object' && !Array.isArray(decoded)) {
      return decoded as Record<string, unknown>;
    }
  } catch {
    // Ignore non-JSON candidate
  }
  return null;
}

/**
 * Safely extracts the outermost valid JSON object from raw model output:
 * 1. Direct JSON object.
 * 2. Markdown code fence (```json ... ``` or ``` ... ```), even with surrounding prose.
 * 3. Outermost balanced {...} object surrounded by explanatory prose.
 */
export function extractJsonObject(raw: string): {
  parsed: Record<string, unknown>;
  extractedFromProse: boolean;
} | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;

  // 1. Direct JSON object
  const direct = tryParseJsonObject(trimmed);
  if (direct) {
    return { parsed: direct, extractedFromProse: false };
  }

  // 2. Scan fenced code blocks linearly (no fragile nested-brace regex)
  let searchFrom = 0;
  while (searchFrom < trimmed.length) {
    const openIdx = trimmed.indexOf('```', searchFrom);
    if (openIdx === -1) break;
    const afterOpen = openIdx + 3;
    const lineEnd = trimmed.indexOf('\n', afterOpen);
    if (lineEnd === -1) break;
    const closeIdx = trimmed.indexOf('```', lineEnd + 1);
    if (closeIdx === -1) break;
    const block = trimmed.slice(lineEnd + 1, closeIdx).trim();
    const fenceParsed = tryParseJsonObject(block);
    if (fenceParsed) {
      const hasProseOutside =
        trimmed.slice(0, openIdx).trim().length > 0 ||
        trimmed.slice(closeIdx + 3).trim().length > 0;
      return { parsed: fenceParsed, extractedFromProse: hasProseOutside };
    }
    const nested = findBalancedJsonObjects(block);
    for (const candidate of nested) {
      const parsedNested = tryParseJsonObject(candidate);
      if (parsedNested) {
        return { parsed: parsedNested, extractedFromProse: true };
      }
    }
    searchFrom = closeIdx + 3;
  }

  // 3. Outermost balanced JSON object anywhere in prose
  const candidates = findBalancedJsonObjects(trimmed);
  for (const candidate of candidates) {
    const parsedCandidate = tryParseJsonObject(candidate);
    if (parsedCandidate) {
      return { parsed: parsedCandidate, extractedFromProse: true };
    }
  }

  return null;
}

function extractResponsesOutputText(parsed: Record<string, unknown>): string | null {
  // Official Responses API convenience field
  if (typeof parsed.output_text === 'string' && parsed.output_text.trim().length > 0) {
    return parsed.output_text.trim();
  }

  // Official Responses API `output` array: [{ type: 'message', content: [{ type: 'output_text', text: '...' }] }]
  if (Array.isArray(parsed.output)) {
    const chunks: string[] = [];
    for (const item of parsed.output) {
      if (!item || typeof item !== 'object') continue;
      const rec = item as Record<string, unknown>;
      if (rec.type === 'reasoning') continue;

      if (typeof rec.text === 'string' && rec.text.trim().length > 0) {
        chunks.push(rec.text.trim());
      }

      if (Array.isArray(rec.content)) {
        for (const part of rec.content) {
          if (!part || typeof part !== 'object') continue;
          const p = part as Record<string, unknown>;
          if (
            (p.type === 'output_text' || p.type === 'text' || p.type === undefined) &&
            typeof p.text === 'string' &&
            p.text.trim().length > 0
          ) {
            chunks.push(p.text.trim());
          }
        }
      }
    }
    if (chunks.length > 0) {
      return chunks.join('\n').trim();
    }
  }

  // Fallback compatibility if an OpenAI-compatible wrapper returns `choices`
  if (Array.isArray(parsed.choices) && parsed.choices.length > 0) {
    const first = parsed.choices[0] as Record<string, unknown> | undefined;
    const message = first?.message as Record<string, unknown> | undefined;
    if (typeof message?.content === 'string' && message.content.trim().length > 0) {
      return message.content.trim();
    }
  }

  return null;
}

function extractTokenUsage(parsed: Record<string, unknown>): AdaptionTokenUsage | null {
  const raw = parsed.usage;
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const u = raw as Record<string, unknown>;
  const inputRaw = u.input_tokens ?? u.prompt_tokens;
  const outputRaw = u.output_tokens ?? u.completion_tokens;
  const totalRaw = u.total_tokens;

  const inputTokens = typeof inputRaw === 'number' && Number.isFinite(inputRaw) ? inputRaw : null;
  const outputTokens = typeof outputRaw === 'number' && Number.isFinite(outputRaw) ? outputRaw : null;
  const totalTokens = typeof totalRaw === 'number' && Number.isFinite(totalRaw) ? totalRaw : null;

  if (inputTokens === null && outputTokens === null && totalTokens === null) {
    return null;
  }
  return { inputTokens, outputTokens, totalTokens };
}

export function validateAndNormalizeSections(raw: unknown): {
  sections: AdaptionAnalysisSections;
  truncationWarnings: AdaptionValidationWarning[];
} | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const candidate = raw as Record<string, unknown>;
  const truncationWarnings: AdaptionValidationWarning[] = [];

  const situation = asTrackedString(
    candidate.wildfireSituationAnalysis,
    'wildfireSituationAnalysis',
    MAX_SECTION_STRING_CHARS,
    truncationWarnings
  );
  const highRisk = asTrackedStringArray(
    candidate.highRiskRegionExplanations,
    'highRiskRegionExplanations',
    truncationWarnings
  );
  const infrastructureThreats = asTrackedStringArray(
    candidate.infrastructureThreats,
    'infrastructureThreats',
    truncationWarnings
  );
  const resourceAssessment = asTrackedStringArray(
    candidate.resourceDeploymentAssessment,
    'resourceDeploymentAssessment',
    truncationWarnings
  );
  const recommendations = asTrackedStringArray(
    candidate.alternativeInterventionRecommendations,
    'alternativeInterventionRecommendations',
    truncationWarnings
  );
  const comparison = asTrackedString(
    candidate.baselineVsOptimizedExplanation,
    'baselineVsOptimizedExplanation',
    MAX_SECTION_STRING_CHARS,
    truncationWarnings
  );
  const limits = asTrackedString(
    candidate.uncertaintyAndLimits,
    'uncertaintyAndLimits',
    MAX_SECTION_STRING_CHARS,
    truncationWarnings
  );

  if (
    !situation ||
    !highRisk ||
    !infrastructureThreats ||
    !resourceAssessment ||
    !recommendations ||
    !comparison ||
    !limits
  ) {
    return null;
  }

  return {
    sections: {
      wildfireSituationAnalysis: situation,
      highRiskRegionExplanations: highRisk,
      infrastructureThreats,
      resourceDeploymentAssessment: resourceAssessment,
      alternativeInterventionRecommendations: recommendations,
      baselineVsOptimizedExplanation: comparison,
      uncertaintyAndLimits: limits,
    },
    truncationWarnings,
  };
}

/**
 * Lightweight, non-mutating post-parse grounding validation against the exact
 * AdaptionWildfireContext sent with the request. Never rewrites AI claims.
 */
export function validateAdaptionGrounding(
  sections: AdaptionAnalysisSections,
  context: AdaptionWildfireContext,
  options?: {
    truncationWarnings?: AdaptionValidationWarning[];
    upstreamIncomplete?: boolean;
    extractedFromProse?: boolean;
  }
): AdaptionValidationReport {
  const warnings: AdaptionValidationWarning[] = [...(options?.truncationWarnings ?? [])];
  const extractedFromProse = options?.extractedFromProse === true;

  if (options?.upstreamIncomplete) {
    warnings.push({
      code: 'RESPONSE_TRUNCATED',
      section: 'response',
      severity: 'warning',
      message: 'Adaption Responses API reported status "incomplete" (output may be truncated).',
      expected: 'completed',
      observed: 'incomplete',
    });
  }

  if (extractedFromProse) {
    warnings.push({
      code: 'EXTRACTED_FROM_PROSE',
      section: 'response',
      severity: 'info',
      message: 'Structured JSON was extracted from surrounding prose or code fences.',
    });
  }

  // 1. Experiment grounding checks
  const hasExperiment =
    context.optimizationAndEvaluation.hasLatestExperiment &&
    context.optimizationAndEvaluation.latestExperiment !== null;
  const expText = sections.baselineVsOptimizedExplanation;

  if (!hasExperiment) {
    const pctRegex = /\b\d+(?:\.\d+)?\s*(?:%|percent\b)/gi;
    let pctMatch: RegExpExecArray | null;
    while ((pctMatch = pctRegex.exec(expText)) !== null) {
      if (!isNegatedPrefix(expText, pctMatch.index)) {
        warnings.push({
          code: 'EXPERIMENT_UNSUPPORTED_PERCENTAGE',
          section: 'baselineVsOptimizedExplanation',
          severity: 'warning',
          message: `No controlled experiment is attached, but baselineVsOptimizedExplanation contains a percentage (${pctMatch[0]}).`,
          expected: 'No percentage comparisons (hasLatestExperiment=false)',
          observed: pctMatch[0],
        });
        break;
      }
    }

    const expIdMatch = expText.match(/\bEXP-[A-Z0-9-]+\b/);
    if (expIdMatch) {
      warnings.push({
        code: 'EXPERIMENT_ID_MISMATCH',
        section: 'baselineVsOptimizedExplanation',
        severity: 'warning',
        message: `No controlled experiment is attached, but baselineVsOptimizedExplanation cites experiment ID "${expIdMatch[0]}".`,
        expected: 'none',
        observed: expIdMatch[0],
      });
    }

    const compRegex =
      /\b(?:burned|saved|consumed|travel(?:ed|led)|extinguished|containment|reduced?|improved?|faster|slower|lower|higher)\b[^.?!]{0,35}\b\d+(?:\.\d+)?\s*(?:ha|hectares?|km|min(?:utes?)?|m\b|cells?|units?)\b|\b\d+(?:\.\d+)?\s*(?:ha|km|cells?|units?)\s*(?:vs\.?|versus|compared to)\s*\d+(?:\.\d+)?\s*(?:ha|km|cells?|units?)\b/gi;
    let compMatch: RegExpExecArray | null;
    while ((compMatch = compRegex.exec(expText)) !== null) {
      if (!isNegatedPrefix(expText, compMatch.index)) {
        warnings.push({
          code: 'EXPERIMENT_UNSUPPORTED_COMPARISON',
          section: 'baselineVsOptimizedExplanation',
          severity: 'warning',
          message: `No controlled experiment is attached, but baselineVsOptimizedExplanation contains a numerical comparison ("${compMatch[0].trim()}").`,
          expected: 'No numerical comparisons (hasLatestExperiment=false)',
          observed: compMatch[0].trim(),
        });
        break;
      }
    }

    const winnerRegex =
      /\b(?:outperform(?:ed|s|ing)?|superior|better than|worse than|more effective|less effective|won\b|winner|clear advantage|beats?\b|proved more|demonstrated (?:a|an)?\s*(?:clear\s+)?(?:gain|advantage|improvement))/gi;
    let winnerMatch: RegExpExecArray | null;
    while ((winnerMatch = winnerRegex.exec(expText)) !== null) {
      if (!isNegatedPrefix(expText, winnerMatch.index)) {
        warnings.push({
          code: 'EXPERIMENT_UNSUPPORTED_WINNER',
          section: 'baselineVsOptimizedExplanation',
          severity: 'warning',
          message: `No controlled experiment is attached, but baselineVsOptimizedExplanation implies a superior strategy ("${winnerMatch[0]}").`,
          expected: 'No superiority/winner claims (hasLatestExperiment=false)',
          observed: winnerMatch[0],
        });
        break;
      }
    }
  } else {
    const citedId = expText.match(/\bEXP-[A-Z0-9-]+\b/);
    const expectedId = context.optimizationAndEvaluation.latestExperiment!.id;
    if (citedId && citedId[0] !== expectedId) {
      warnings.push({
        code: 'EXPERIMENT_ID_MISMATCH',
        section: 'baselineVsOptimizedExplanation',
        severity: 'warning',
        message: `Cited experiment ID "${citedId[0]}" does not match attached experiment "${expectedId}".`,
        expected: expectedId,
        observed: citedId[0],
      });
    }
  }

  // 2. Numeric claims vs. simulation & fleet context
  const situationText = sections.wildfireSituationAnalysis;
  const { burningCells, burnedCells, totalAffectedHa } = context.simulation.metrics;

  const burningMatch =
    situationText.match(/\b(\d+(?:,\d+)*)\s+(?:currently\s+|active\s+)?burning\s+cell(?:s|\(s\))?\b/i) ??
    situationText.match(/\bburningCells\s*[:=]\s*(\d+(?:,\d+)*)\b/i);
  if (burningMatch) {
    const observed = parseNumericToken(burningMatch[1]);
    if (observed !== burningCells) {
      warnings.push({
        code: 'BURNING_CELLS_MISMATCH',
        section: 'wildfireSituationAnalysis',
        severity: 'warning',
        message: `Reported burning cell count (${observed}) does not match attached simulation context (${burningCells}).`,
        expected: String(burningCells),
        observed: String(observed),
      });
    }
  }

  const burnedMatch =
    situationText.match(/\b(\d+(?:,\d+)*)\s+(?:already\s+)?burned\s+cell(?:s|\(s\))?\b/i) ??
    situationText.match(/\bburnedCells\s*[:=]\s*(\d+(?:,\d+)*)\b/i);
  if (burnedMatch) {
    const observed = parseNumericToken(burnedMatch[1]);
    if (observed !== burnedCells) {
      warnings.push({
        code: 'BURNED_CELLS_MISMATCH',
        section: 'wildfireSituationAnalysis',
        severity: 'warning',
        message: `Reported burned cell count (${observed}) does not match attached simulation context (${burnedCells}).`,
        expected: String(burnedCells),
        observed: String(observed),
      });
    }
  }

  const affectedHaMatch =
    situationText.match(/\b(\d+(?:,\d+)*(?:\.\d+)?)\s+(?:total\s+)?affected\s+(?:ha|hectares?)\b/i) ??
    situationText.match(/\btotalAffectedHa\s*[:=]\s*(\d+(?:,\d+)*(?:\.\d+)?)\b/i);
  if (affectedHaMatch) {
    const observed = parseNumericToken(affectedHaMatch[1]);
    if (Math.abs(observed - totalAffectedHa) > 0.15) {
      warnings.push({
        code: 'AFFECTED_HA_MISMATCH',
        section: 'wildfireSituationAnalysis',
        severity: 'warning',
        message: `Reported total affected hectares (${observed}) does not match attached simulation context (${totalAffectedHa}).`,
        expected: String(totalAffectedHa),
        observed: String(observed),
      });
    }
  }

  const resourceText = sections.resourceDeploymentAssessment.join(' ');
  const idleUnitsCount = context.multiAgent.agents.filter((a) => a.status === 'idle').length;

  const totalUnitsMatch = resourceText.match(
    /\b(\d+)\s+(?:configured|total)\s+(?:firefighting\s+)?unit(?:s|\(s\))?\b/i
  );
  if (totalUnitsMatch) {
    const observed = parseNumericToken(totalUnitsMatch[1]);
    if (observed !== context.multiAgent.totalUnits) {
      warnings.push({
        code: 'UNITS_COUNT_MISMATCH',
        section: 'resourceDeploymentAssessment',
        severity: 'warning',
        message: `Reported total unit count (${observed}) does not match attached fleet context (${context.multiAgent.totalUnits}).`,
        expected: String(context.multiAgent.totalUnits),
        observed: String(observed),
      });
    }
  }

  const idleUnitsMatch = resourceText.match(
    /\b(\d+)\s+(?:idle|available)\s+(?:firefighting\s+)?unit(?:s|\(s\))?\b/i
  );
  if (idleUnitsMatch) {
    const observed = parseNumericToken(idleUnitsMatch[1]);
    if (observed !== idleUnitsCount) {
      warnings.push({
        code: 'UNITS_COUNT_MISMATCH',
        section: 'resourceDeploymentAssessment',
        severity: 'warning',
        message: `Reported idle/available unit count (${observed}) does not match attached fleet context (${idleUnitsCount}).`,
        expected: String(idleUnitsCount),
        observed: String(observed),
      });
    }
  }

  const waterPctMatch =
    resourceText.match(/\b(\d+(?:\.\d+)?)\s*%\s+(?:total\s+)?(?:water|resource)(?:\s+capacity)?\s+remaining\b/i) ??
    resourceText.match(/\bremaining\s+(?:water|resource)(?:\s+capacity)?\s*[:=]\s*(\d+(?:\.\d+)?)\s*%/i);
  if (waterPctMatch) {
    const observed = parseNumericToken(waterPctMatch[1]);
    if (Math.abs(observed - context.multiAgent.remainingResourcePct) > 1.0) {
      warnings.push({
        code: 'WATER_PCT_MISMATCH',
        section: 'resourceDeploymentAssessment',
        severity: 'warning',
        message: `Reported remaining water capacity (${observed}%) does not match attached fleet context (${context.multiAgent.remainingResourcePct}%).`,
        expected: `${context.multiAgent.remainingResourcePct}%`,
        observed: `${observed}%`,
      });
    }
  }

  const waterConsumedMatch = resourceText.match(
    /\b(\d+(?:,\d+)*)\s+(?:total\s+)?water\s+units?\s+(?:spent|consumed)\b/i
  );
  if (waterConsumedMatch) {
    const observed = parseNumericToken(waterConsumedMatch[1]);
    if (Math.abs(observed - context.multiAgent.totalResourceConsumption) > 1) {
      warnings.push({
        code: 'WATER_CONSUMED_MISMATCH',
        section: 'resourceDeploymentAssessment',
        severity: 'warning',
        message: `Reported water units consumed (${observed}) does not match attached fleet context (${context.multiAgent.totalResourceConsumption}).`,
        expected: String(context.multiAgent.totalResourceConsumption),
        observed: String(observed),
      });
    }
  }

  // 3. Synthetic/procedural demonstration data disclosure check
  const hasSyntheticDisclosure = /\b(?:synthetic|procedur(?:al|ally)\s+generated)\b/i.test(
    sections.uncertaintyAndLimits
  );
  if (!hasSyntheticDisclosure) {
    warnings.push({
      code: 'MISSING_SYNTHETIC_DISCLOSURE',
      section: 'uncertaintyAndLimits',
      severity: 'warning',
      message:
        'uncertaintyAndLimits did not explicitly disclose that the demonstration simulation uses synthetic/procedurally generated data.',
    });
  }

  // 4. Predictive model provenance mismatch check (non-blocking)
  const narrativeSectionsForModel: Array<{
    section: keyof AdaptionAnalysisSections;
    texts: string[];
  }> = [
    { section: 'wildfireSituationAnalysis', texts: [sections.wildfireSituationAnalysis] },
    { section: 'highRiskRegionExplanations', texts: sections.highRiskRegionExplanations },
    { section: 'infrastructureThreats', texts: sections.infrastructureThreats ?? [] },
    { section: 'baselineVsOptimizedExplanation', texts: [sections.baselineVsOptimizedExplanation] },
    { section: 'uncertaintyAndLimits', texts: [sections.uncertaintyAndLimits] },
  ];

  const isHeuristicOnly =
    context.predictive.modelSource === 'heuristic_baseline' ||
    context.predictive.isTrainedMlModel === false;

  if (isHeuristicOnly) {
    for (const entry of narrativeSectionsForModel) {
      const mlClaim = findUnnegatedSentenceMatch(
        entry.texts,
        /\b(?:trained\s+random\s+forest|random\s+forest\s+(?:classifier|model|predictions?)|trained\s+(?:ml|machine[- ]learning)\s+model|ml\s+classifier)\b/i
      );
      if (mlClaim) {
        warnings.push({
          code: 'MODEL_PROVENANCE_MISMATCH',
          section: entry.section,
          severity: 'warning',
          message: `${entry.section} describes a trained ML / Random Forest model ("${mlClaim}"), but predictive.modelSource is "${context.predictive.modelSource}".`,
          expected: 'heuristic_baseline (no trained ML model)',
          observed: mlClaim,
        });
        break;
      }
      const metricClaim = findUnnegatedSentenceMatch(
        entry.texts,
        /\b(?:held[- ]out\s+)?(?:test\s+)?(?:accuracy|macro[- ]?f1|macro[- ]?precision|macro[- ]?recall|f1[- ]score)\b[^.?!]{0,25}\b\d+(?:\.\d+)?\s*%|\b(?:accuracy|macro[- ]?f1)\s*[:=]\s*0?\.\d+/i
      );
      if (metricClaim) {
        warnings.push({
          code: 'MODEL_PROVENANCE_MISMATCH',
          section: entry.section,
          severity: 'warning',
          message: `${entry.section} cites ML evaluation metrics ("${metricClaim}") while predictive.modelSource is "${context.predictive.modelSource}" with no trained model.`,
          expected: 'No ML evaluation metrics (modelMetrics=null)',
          observed: metricClaim,
        });
        break;
      }
    }
  } else if (context.predictive.modelMetrics === null) {
    for (const entry of narrativeSectionsForModel) {
      const metricClaim = findUnnegatedSentenceMatch(
        entry.texts,
        /\b(?:held[- ]out\s+)?(?:test\s+)?(?:accuracy|macro[- ]?f1|macro[- ]?precision|macro[- ]?recall|f1[- ]score)\b[^.?!]{0,25}\b\d+(?:\.\d+)?\s*%|\b(?:accuracy|macro[- ]?f1)\s*[:=]\s*0?\.\d+/i
      );
      if (metricClaim) {
        warnings.push({
          code: 'MODEL_PROVENANCE_MISMATCH',
          section: entry.section,
          severity: 'warning',
          message: `${entry.section} cites ML evaluation metrics ("${metricClaim}"), but predictive.modelMetrics is null.`,
          expected: 'No evaluation metrics (modelMetrics=null)',
          observed: metricClaim,
        });
        break;
      }
    }
  }

  // 5. Uncalibrated probability claim check (non-blocking)
  const allNarrativeSections: Array<{
    section: keyof AdaptionAnalysisSections;
    texts: string[];
  }> = [
    { section: 'wildfireSituationAnalysis', texts: [sections.wildfireSituationAnalysis] },
    { section: 'highRiskRegionExplanations', texts: sections.highRiskRegionExplanations },
    { section: 'infrastructureThreats', texts: sections.infrastructureThreats ?? [] },
    { section: 'resourceDeploymentAssessment', texts: sections.resourceDeploymentAssessment },
    {
      section: 'alternativeInterventionRecommendations',
      texts: sections.alternativeInterventionRecommendations,
    },
    { section: 'baselineVsOptimizedExplanation', texts: [sections.baselineVsOptimizedExplanation] },
    { section: 'uncertaintyAndLimits', texts: [sections.uncertaintyAndLimits] },
  ];

  for (const entry of allNarrativeSections) {
    const probClaim =
      findUnnegatedSentenceMatch(
        entry.texts,
        /\b(?:calibrated\s+(?:wildfire\s+|ignition\s+|fire\s+)?probabilit(?:y|ies)|real[- ]world\s+(?:wildfire\s+)?ignition\s+probabilit(?:y|ies)|true\s+(?:ignition\s+|wildfire\s+)?probabilit(?:y|ies)|calibrated\s+likelihoods?|operational\s+ignition\s+probabilit(?:y|ies))\b/i
      ) ??
      findUnnegatedSentenceMatch(
        entry.texts,
        /\b\d+(?:\.\d+)?\s*%\s+(?:real[- ]world\s+)?(?:probability|chance|likelihood)\s+of\s+(?:ignition|wildfire|burning)\b/i
      );
    if (probClaim) {
      warnings.push({
        code: 'UNCALIBRATED_PROBABILITY_CLAIM',
        section: entry.section,
        severity: 'warning',
        message: `${entry.section} characterizes model outputs as calibrated or real-world ignition probabilities ("${probClaim}"), whereas outputs are uncalibrated.`,
        expected: 'Uncalibrated model scores / leaf class proportions',
        observed: probClaim,
      });
      break;
    }
  }

  // 6. Unsupported projected spread check (non-blocking)
  if (context.simulation.projectedSpreadAvailable !== true) {
    const spreadSections: Array<{
      section: keyof AdaptionAnalysisSections;
      texts: string[];
    }> = [
      { section: 'wildfireSituationAnalysis', texts: [sections.wildfireSituationAnalysis] },
      { section: 'highRiskRegionExplanations', texts: sections.highRiskRegionExplanations },
      { section: 'infrastructureThreats', texts: sections.infrastructureThreats ?? [] },
      {
        section: 'alternativeInterventionRecommendations',
        texts: sections.alternativeInterventionRecommendations,
      },
    ];
    for (const entry of spreadSections) {
      const spreadClaim =
        findUnnegatedSentenceMatch(
          entry.texts,
          /\b(?:will|expected\s+to|projected\s+to|forecast(?:ed)?\s+to|predicted\s+to)\s+(?:burn|spread|reach|expand|grow|consume|impact)\b[^.?!]{0,55}\b(?:\d+(?:\.\d+)?\s*(?:ha|hectares?|km|cells?|hours?|hrs?|minutes?|min\b)|within\s+\d+)/i
        ) ??
        findUnnegatedSentenceMatch(
          entry.texts,
          /\b(?:projected\s+(?:burned\s+area|spread|footprint)|containment\s+ETA|estimated\s+time\s+to\s+containment)\b[^.?!]{0,35}\b\d+(?:\.\d+)?\s*(?:ha|hectares?|km|cells?|hours?|hrs?|minutes?|min\b)/i
        );
      if (spreadClaim) {
        warnings.push({
          code: 'PROJECTED_SPREAD_UNSUPPORTED',
          section: entry.section,
          severity: 'warning',
          message: `${entry.section} states a future spread timeline or projected area ("${spreadClaim}") when projectedSpreadAvailable is false.`,
          expected: 'No projected future spread hectares or ETAs',
          observed: spreadClaim,
        });
        break;
      }
    }
  }

  // 7. Unsupported external observation or zero-fire history check (non-blocking)
  const externalObsPresent = context.environmentalProvenance?.externalObservationsIntegrated === true;
  const historicalAbsent = context.environmentalProvenance?.historicalFireData?.present === false;

  for (const entry of allNarrativeSections) {
    let flagged = false;
    if (!externalObsPresent) {
      const extClaim =
        findUnnegatedSentenceMatch(
          entry.texts,
          /\b(?:live|real[- ]time|actual|observed|measured)\s+(?:satellite|MODIS|VIIRS|weather[- ]station|RAWS|anemometer|DEM|LiDAR|field|ground[- ]sensor)\s+(?:data|observations?|readings?|imagery|measurements?|telemetry)\b/i
        ) ??
        findUnnegatedSentenceMatch(
          entry.texts,
          /\b(?:derived\s+from|sourced\s+from|based\s+on|using)\s+(?:live\s+)?(?:satellite|MODIS|VIIRS|weather[- ]station|RAWS|field)\s+(?:observations?|data|readings?|imagery)\b/i
        );
      if (extClaim) {
        warnings.push({
          code: 'EXTERNAL_OBSERVATION_UNSUPPORTED',
          section: entry.section,
          severity: 'warning',
          message: `${entry.section} claims live or external sensor/satellite/weather-station observations ("${extClaim}") while externalObservationsIntegrated is false.`,
          expected: 'Synthetic/procedural spatial layers and scenario-configured weather',
          observed: extClaim,
        });
        flagged = true;
      }
    }
    if (!flagged && historicalAbsent) {
      const zeroHistClaim =
        findUnnegatedSentenceMatch(
          entry.texts,
          /\b(?:verified|confirmed|proven|established)\s+(?:zero[- ]fire|no\s+historical\s+fire|fire[- ]free)\s+history\b/i
        ) ??
        findUnnegatedSentenceMatch(
          entry.texts,
          /\b(?:proves?|confirms?|demonstrates?|indicates?)\s+(?:a\s+)?(?:zero[- ]fire|fire[- ]free|no\s+historical\s+fire)\s+history\b/i
        ) ??
        findUnnegatedSentenceMatch(
          entry.texts,
          /\b(?:zero|no)\s+historical\s+(?:fires?|wildfires?|ignitions?)\s+(?:occurred|verified|confirmed)\b/i
        );
      if (zeroHistClaim) {
        warnings.push({
          code: 'EXTERNAL_OBSERVATION_UNSUPPORTED',
          section: entry.section,
          severity: 'warning',
          message: `${entry.section} treats absent historical fire data as verified zero-fire history ("${zeroHistClaim}"), whereas historicalFireData.present is false.`,
          expected: 'Missing historical data defaults to 0 (not verified zero-fire history)',
          observed: zeroHistClaim,
        });
        flagged = true;
      }
    }
    if (flagged) break;
  }

  const wasTruncated = warnings.some((w) => w.code === 'RESPONSE_TRUNCATED');
  const hasWarning = warnings.some((w) => w.severity === 'warning');
  const status: AdaptionValidationReport['status'] = wasTruncated
    ? 'truncated'
    : hasWarning
      ? 'passed_with_warnings'
      : 'passed';

  return {
    status,
    isComplete: !wasTruncated,
    wasTruncated,
    extractedFromProse,
    warnings,
    checkedAt: new Date().toISOString(),
  };
}

function sanitizeUpstreamErrorMessage(rawText: string): string {
  try {
    const parsed = JSON.parse(rawText) as Record<string, unknown>;
    const errObj =
      parsed.error && typeof parsed.error === 'object'
        ? (parsed.error as Record<string, unknown>)
        : parsed;
    const msg = asString(errObj.message, 280) || asString(errObj.detail, 280);
    if (msg) {
      return msg.replace(/Bearer\s+[A-Za-z0-9._-]+/gi, 'Bearer [REDACTED]');
    }
  } catch {
    // Ignore non-JSON error body
  }
  return '';
}

export function buildResponsesInstructions(): string {
  return [
    'You are an analytical wildfire operations decision-support advisor for THE FIRELINE.',
    'All inputs come from a synthetic, procedurally generated 64x64 cellular automaton demonstration simulation (100m x 100m = 1 ha per cell, 10 min per step), paired with a predictive risk module, multi-agent fleet telemetry, Hungarian allocation, and optional Baseline vs. Optimised experiment metrics.',
    'Your role is STRICTLY advisory and read-only. You cannot modify simulation state, fire propagation, predictive risk scores and uncalibrated model outputs, unit movement, or Hungarian assignments.',
    '',
    'MANDATORY SCIENTIFIC GROUNDING RULES:',
    '1. WIND DIRECTION: environment.windDirectionDeg is the meteorological FROM direction. Example: 315° means wind comes FROM NW and travels TOWARD SE (so SE is downwind and NW is upwind). Base every downwind spread statement and containment placement strictly on the TOWARD direction.',
    '2. FIRE STATE & CONTAINMENT DISTINCTION: Never conflate: (a) metrics.burningCells = currently burning active flames right now; (b) metrics.burnedCells = cells already burned (historical scar); (c) projected future spread = unattached unless projectedSpreadAvailable is true. If projectedSpreadAvailable is false/absent, never invent future spread timelines, projected hectares, or containment ETAs. Furthermore, metrics.containmentEstimatePct is a Geometric Perimeter Protection Estimate (Water/Firebreak edges vs. exposed unburned combustible edges, excluding Burned interior cells), NOT an operational fireline containment forecast; CA edge propagation probability is only a one-step experimental simulation transition probability.',
    '3. DISTINCT SCORE SCALES (NEVER CONFLATE): Keep these three scales strictly separate: (a) CA Simulation Ignition-Risk Index (simulation.sectors[].meanRisk): 0–99 heuristic simulation susceptibility scale (elevated >= 68); (b) Predictive Model Risk Score (predictive.highestRiskRegions[].meanScore and simulation.monitoredInfrastructure[].riskScore): uncalibrated model-derived score, 0–100; (c) Suppression Target Priority (multiAgent.priorityTargets[].priorityScore): tactical dispatch urgency score, 0–100. Never compare or conflate CA risk, predictive risk, and suppression priority.',
    '4. MODEL-SPECIFIC INTERPRETATION RULES:',
    '   - When predictive.modelSource is "heuristic_baseline" (isTrainedMlModel is false): scores use a deterministic weighted heuristic sum with direct class thresholds (MODERATE >= 32, HIGH >= 52, CRITICAL >= 72). These thresholds (32, 52, 72) apply ONLY to heuristic_baseline. Never call it a trained ML/Random Forest model and never fabricate accuracy, precision, recall, F1, or validation metrics.',
    '   - When predictive.modelSource is "trained_random_forest": each tree contributes empirical class proportions from its reached terminal leaf, averaged into Forest-Averaged Leaf Class Proportions (uncalibrated model outputs, not calibrated wildfire probabilities). Predicted class is selected independently using argMax4, while riskScore = 0*pLOW + 38*pMODERATE + 68*pHIGH + 98*pCRITICAL. Predicted class and numerical riskScore can diverge near class boundaries. NEVER apply heuristic thresholds of 32, 52, or 72 to trained RF predictions. Cite ONLY supplied modelMetrics and disclose datasetClassification, validationMethod, testCount, missingTestClasses, and evaluationWarnings when present.',
    '5. FEATURE IMPORTANCE & ATTRIBUTION RULES: Check predictive.factorMethodology (and modelSource). When "rf_mdi_in_sample_gini", predictive.topContributingFactors represent in-sample training-partition Gini Mean Decrease in Impurity (MDI)—NOT local tree-path explanations, held-out predictive importance, or causal attribution—and continuous/correlated features can distort or redistribute MDI importance. When "heuristic_weights", they represent static baseline weights, NOT learned ML importance.',
    '6. EXPERIMENT GROUNDING: If optimizationAndEvaluation.hasLatestExperiment is false, baselineVsOptimizedExplanation MUST explicitly state that no controlled experiment is attached, and MUST contain zero invented comparisons, zero improvement percentages, and zero claims that Baseline or Optimised allocation is superior. If true, cite ONLY supplied experiment metrics and never invent missing metrics.',
    '7. PROVENANCE, OBSERVATIONS & CALIBRATION LIMITS: Never describe predictive scores or leaf proportions as calibrated or real-world ignition probabilities. Never claim live satellite, weather-station, or other external observations unless environmentalProvenance.externalObservationsIntegrated is explicitly true. Never interpret missing historical fire data (historicalFireData.present === false) as verified zero-fire history. If simulation.gridProvenance.isExactLiveClientGrid is false, note that spatial cell data is a server-side default-seed reconstruction. uncertaintyAndLimits MUST explicitly state that the terrain/environmental/simulation inputs are synthetic/procedurally generated for demonstration and are NOT validated real-world wildfire predictions.',
    '8. CONCISENESS & EFFICIENCY: Preserve all 7 JSON keys below, avoid repeating the same metrics across sections, keep prose crisp and direct, and target approximately 1,500–2,000 total output tokens.',
    '',
    'Ground every statement strictly in the supplied numeric telemetry. Do not invent coordinates, assets, metrics, weather changes, or experiment outcomes.',
    'Respond ONLY with a single valid JSON object (no markdown fences, no commentary outside JSON) matching these exact keys and types:',
    '{',
    '  "wildfireSituationAnalysis": string, // Concise executive summary: active burningCells, already burnedCells, totalAffectedHa, spreadRate, geometric perimeter protection estimate (not operational containment), wind FROM->TO, humidity/fuel context',
    '  "highRiskRegionExplanations": string[], // 2-4 concise items explicitly distinguishing CA Simulation Ignition-Risk Index (0-99) from Predictive Model Risk Score (0-100, uncalibrated), naming modelSource and factorMethodology correctly',
    '  "infrastructureThreats": string[], // 2-4 concise assessments of monitoredInfrastructure (explicitly on uncalibrated predictive model score scale 0-100)',
    '  "resourceDeploymentAssessment": string[], // 2-4 concise fleet readiness & suppression target priority (0-100 dispatch urgency) assessments strictly from supplied telemetry',
    '  "alternativeInterventionRecommendations": string[], // 2-4 prioritized operational containment tactics placed accurately in the downwind (TOWARD) direction',
    '  "baselineVsOptimizedExplanation": string, // Grounded comparison of supplied experiment metrics ONLY, or explicit statement that no controlled experiment is attached (no invented comparisons/percentages/winner)',
    '  "uncertaintyAndLimits": string // Explicit synthetic/procedural demonstration disclosure, uncalibrated-score & non-validation caveat, model/dataset provenance, and key data limits (e.g., no projected spread envelopes, no external live observations)',
    '}',
  ].join('\n');
}

export function buildResponsesInput(context: AdaptionWildfireContext): string {
  const windDeg = context.simulation.environment.windDirectionDeg;
  const windFrom = context.simulation.windConvention?.windFrom ?? compassLabel(windDeg);
  const windToward =
    context.simulation.windConvention?.windToward ?? compassLabel((windDeg + 180) % 360);
  const hasExperiment =
    context.optimizationAndEvaluation.hasLatestExperiment &&
    context.optimizationAndEvaluation.latestExperiment !== null;
  const expSummary = hasExperiment
    ? `ATTACHED (${context.optimizationAndEvaluation.latestExperiment!.id}) — cite ONLY supplied metrics; never invent missing values.`
    : 'NONE ATTACHED (hasLatestExperiment=false) — do NOT invent comparisons, improvement percentages, or declare Baseline or Optimised superior.';

  const pred = context.predictive;
  const isTrainedRf = pred.modelSource === 'trained_random_forest';
  const factorMethodology =
    pred.factorMethodology ?? (isTrainedRf ? 'rf_mdi_in_sample_gini' : 'heuristic_weights');
  const factorDescription =
    factorMethodology === 'rf_mdi_in_sample_gini'
      ? 'rf_mdi_in_sample_gini (in-sample training-partition Gini MDI; NOT held-out predictive importance, local tree-path explanation, or causal attribution; continuous/correlated features can distort or redistribute importance)'
      : 'heuristic_weights (static baseline weights; NOT learned ML importance)';

  const predictiveSummary = isTrainedRf
    ? [
        'trained_random_forest',
        'outputs = Forest-Averaged Leaf Class Proportions (uncalibrated empirical leaf averages, NOT calibrated wildfire probabilities)',
        'class selected independently via argMax4; riskScore = 0*pLOW + 38*pMODERATE + 68*pHIGH + 98*pCRITICAL (class and score can diverge near boundaries; NEVER apply heuristic thresholds 32/52/72)',
        pred.modelMetrics ? 'modelMetrics present (use ONLY supplied values)' : 'modelMetrics is null (do NOT invent metrics)',
      ].join('; ')
    : 'heuristic_baseline (deterministic weighted heuristic score; thresholds MODERATE >= 32, HIGH >= 52, CRITICAL >= 72 apply ONLY to heuristic_baseline; NOT a trained ML model; do NOT invent accuracy/precision/recall/F1)';

  const evalDetailsParts: string[] = [];
  if (pred.datasetClassification !== undefined) {
    evalDetailsParts.push(`datasetClassification=${pred.datasetClassification}`);
  }
  if (pred.validationMethod !== undefined) {
    evalDetailsParts.push(`validationMethod=${pred.validationMethod} (no incident, spatial, or temporal holdout)`);
  }
  if (pred.preprocessingScope !== undefined) {
    evalDetailsParts.push(`preprocessingScope=${pred.preprocessingScope}`);
  }
  if (pred.trainCount !== undefined || pred.testCount !== undefined) {
    evalDetailsParts.push(
      `split=${pred.trainCount ?? 'unknown'} train / ${pred.testCount ?? 'unknown'} held-out test`
    );
  }
  if (pred.evaluatedClassCount !== undefined) {
    evalDetailsParts.push(`evaluatedClasses=${pred.evaluatedClassCount}/4`);
  }
  if (pred.missingTestClasses && pred.missingTestClasses.length > 0) {
    evalDetailsParts.push(`missingTestClasses=[${pred.missingTestClasses.join(', ')}]`);
  }
  if (pred.evaluationWarnings && pred.evaluationWarnings.length > 0) {
    evalDetailsParts.push(
      `evaluationWarnings=[${pred.evaluationWarnings.map((w) => `${w.code}: ${w.message}`).join(' | ')}]`
    );
  }

  const projectedSpreadLine = context.simulation.projectedSpreadAvailable
    ? 'ATTACHED'
    : 'NOT ATTACHED (do NOT invent future spread hectares, timelines, or containment ETAs)';

  const prov = context.environmentalProvenance;
  const externalObsLine = prov
    ? prov.externalObservationsIntegrated
      ? `true (provider=${prov.spatialLayers.providerId ?? 'unknown'})`
      : 'false (synthetic/procedural spatial layers + scenario-configured weather; NEVER claim live satellite or weather-station observations)'
    : 'not_attached (do NOT claim live satellite or weather-station observations)';
  const historicalLine = prov
    ? prov.historicalFireData.present
      ? `present=true (sourceClassification=${prov.historicalFireData.sourceClassification})`
      : 'present=false (missing data defaults to 0; NEVER interpret as verified zero-fire history)'
    : 'not_attached (do NOT claim verified zero-fire history)';
  const gridProvLine = context.simulation.gridProvenance
    ? `${context.simulation.gridProvenance.source} (isExactLiveClientGrid=${context.simulation.gridProvenance.isExactLiveClientGrid}${context.simulation.gridProvenance.note ? ` — ${context.simulation.gridProvenance.note}` : ''})`
    : null;

  return [
    `Focus Topic: ${context.focusTopic}`,
    '',
    'Explicit Grounding Facts (authoritative constraints):',
    `- Wind Direction: ${windDeg}° (meteorological FROM direction) = FROM ${windFrom} TOWARD ${windToward} (downwind: ${windToward}; upwind: ${windFrom}).`,
    `- Fire State & Geometric Protection: ${context.simulation.metrics.burningCells} currently burning cell(s) (active), ${context.simulation.metrics.burnedCells} already burned cell(s) (historical scar), ${context.simulation.metrics.totalAffectedHa} total affected ha; containmentEstimatePct=${context.simulation.metrics.containmentEstimatePct}% is a geometric Water/Firebreak barrier protection estimate (excludes Burned interior cells; NOT operational fireline containment).`,
    `- Projected Future Spread: ${projectedSpreadLine}.`,
    `- Distinct Scales: CA Simulation Ignition-Risk Index (simulation.sectors[].meanRisk, 0–99, elevated >= 68) != Predictive Model Risk Score (predictive.highestRiskRegions[].meanScore & simulation.monitoredInfrastructure[].riskScore, uncalibrated 0–100) != Suppression Target Priority (multiAgent.priorityTargets[].priorityScore, tactical dispatch urgency 0–100).`,
    `- Predictive Model Source & Score Semantics: ${predictiveSummary}.`,
    `- Predictive Factor Methodology: ${factorDescription}.`,
    ...(evalDetailsParts.length > 0
      ? [`- Predictive Dataset & Evaluation Metadata: ${evalDetailsParts.join('; ')}.`]
      : []),
    `- External Observations & Historical Fire Data: externalObservationsIntegrated=${externalObsLine}; historicalFireData=${historicalLine}.`,
    ...(gridProvLine ? [`- Grid Provenance: ${gridProvLine}.`] : []),
    `- Controlled Experiment: ${expSummary}`,
    `- Synthetic Data Disclosure: Terrain and simulation inputs (${context.simulation.presetId}, seed ${context.simulation.seed}) are synthetic/procedurally generated for demonstration — not validated real-world wildfire predictions.`,
    '',
    'Five-Module Wildfire Context JSON:',
    JSON.stringify(context, null, 2),
  ].join('\n');
}

/**
 * Generates a transparent, non-AI deterministic fallback grounded strictly in
 * the actual structured outputs from the simulation subsystems. Explicitly flagged
 * as fallback (isLiveAdaptionResponse: false, isFallback: true, modelReported: null).
 */
export function buildDeterministicFallbackSections(
  ctx: AdaptionWildfireContext,
  reason: string
): AdaptionAnalysisSections {
  const { simulation, predictive, multiAgent, optimizationAndEvaluation } = ctx;
  const windFrom = compassLabel(simulation.environment.windDirectionDeg);
  const windTo = compassLabel((simulation.environment.windDirectionDeg + 180) % 360);
  const sortedSectors = [...simulation.sectors].sort((a, b) => b.meanRisk - a.meanRisk);
  const topSector = sortedSectors[0];
  const isTrainedRf = predictive.modelSource === 'trained_random_forest';
  const factorMethodology =
    predictive.factorMethodology ?? (isTrainedRf ? 'rf_mdi_in_sample_gini' : 'heuristic_weights');

  const situation =
    `[DETERMINISTIC FALLBACK — NOT AN ADAPTION AI RESPONSE] At step ${simulation.tick} (${simulation.elapsedMinutes} min elapsed on ${simulation.presetId}), ` +
    `the 64×64 grid shows ${simulation.metrics.burningCells} currently burning cell(s), ${simulation.metrics.burnedCells} already burned cell(s), ` +
    `and ${simulation.metrics.totalAffectedHa} total affected hectares (${simulation.metrics.spreadRateHaPerHr} ha/hr spread rate; geometric perimeter protection estimate ${simulation.metrics.containmentEstimatePct}%, not operational containment; no projected future spread envelopes attached). ` +
    `Wind is ${simulation.environment.windSpeedKmh} km/h (${simulation.environment.windDirectionDeg}° meteorological FROM ${windFrom} toward downwind ${windTo}) with ${simulation.environment.humidityPct}% relative humidity.`;

  const highRiskExplanations: string[] = [];
  if (topSector) {
    highRiskExplanations.push(
      `CA Simulation Ignition-Risk Index (0–99 heuristic scale): highest sector mean is ${topSector.sector} (${topSector.meanRisk}/99, ${topSector.highRiskCells} cells ≥ 68).`
    );
  }
  const datasetProvenanceNote = isTrainedRf
    ? [
        predictive.datasetSourceName ? `dataset "${predictive.datasetSourceName}"` : 'uploaded dataset',
        predictive.datasetClassification ? `classification: ${predictive.datasetClassification}` : null,
        predictive.testCount !== undefined ? `held-out testCount=${predictive.testCount}` : null,
      ]
        .filter(Boolean)
        .join(', ')
    : null;
  const predictiveModelLabel = isTrainedRf
    ? `trained Random Forest (${datasetProvenanceNote}; uncalibrated Forest-Averaged Leaf Class Proportions with argMax4 class selection and 0*pLOW + 38*pMODERATE + 68*pHIGH + 98*pCRITICAL scoring; heuristic 32/52/72 thresholds do not apply)`
    : 'heuristic baseline (deterministic weighted heuristic scoring system with MODERATE ≥ 32, HIGH ≥ 52, CRITICAL ≥ 72 on an uncalibrated 0–100 scale — not a trained ML model; no validation accuracy metrics)';
  highRiskExplanations.push(
    `Predictive risk model (${predictiveModelLabel}): identifies ${predictive.classCounts.CRITICAL} CRITICAL and ${predictive.classCounts.HIGH} HIGH risk cells.`
  );
  if (predictive.topContributingFactors.length > 0) {
    const top3 = predictive.topContributingFactors
      .slice(0, 3)
      .map((f) => `${f.feature} (${f.importancePct}%)`)
      .join(', ');
    const factorLabel =
      factorMethodology === 'rf_mdi_in_sample_gini'
        ? 'In-sample training Gini MDI factors (not held-out predictive or causal importance; continuous/correlated features may distort shares)'
        : 'Static heuristic baseline weights (non-ML; not learned importance)';
    highRiskExplanations.push(`${factorLabel}: ${top3}.`);
  }
  if (predictive.highestRiskRegions.length > 0) {
    const topRegion = predictive.highestRiskRegions[0];
    const regionScoreNote = isTrainedRf
      ? 'uncalibrated 0–100 RF expected-score scale; class assigned via argMax4 leaf proportions'
      : 'uncalibrated 0–100 heuristic baseline scale';
    highRiskExplanations.push(
      `Predictive risk model peak region is ${topRegion.sector} (${topRegion.quadrant}) classified ${topRegion.dominantClass} (mean ${topRegion.meanScore}/100 on ${regionScoreNote}; ${topRegion.criticalCells} critical / ${topRegion.highCells} high cells).`
    );
  }

  const assets = [...(simulation.monitoredInfrastructure ?? [])].sort((a, b) => b.riskScore - a.riskScore);
  const infrastructureThreats: string[] =
    assets.length > 0
      ? assets.slice(0, 3).map(
          (a) =>
            `${a.name} (${a.assetType}) at (${a.gridCell.x}, ${a.gridCell.y}) carries ${a.riskClass} exposure (${a.riskScore}/100 on uncalibrated predictive model score scale).`
        )
      : ['No per-asset telemetry was attached in this context snapshot; monitor downwind WUI and relay corridors.'];

  const activeUnits = multiAgent.agents.filter((a) => a.status === 'suppressing' || a.status === 'en_route');
  const refillingUnits = multiAgent.agents.filter((a) => a.status === 'refilling');
  const resourceDeploymentAssessment: string[] = [
    `${multiAgent.totalUnits} configured firefighting unit(s): ${activeUnits.length} active/en route, ${refillingUnits.length} refilling, ${multiAgent.remainingResourcePct}% total water capacity remaining.`,
    `Cumulative coordination output: ${multiAgent.successfulSuppressions} cell(s) extinguished across ${multiAgent.totalTravelDistanceKm} km traveled (${multiAgent.totalResourceConsumption} water units spent, avg response ${multiAgent.averageResponseTimeMin} min).`,
    `Unassigned HIGH/CRITICAL suppression priority targets (0–100 tactical dispatch urgency scale, distinct from risk scores): ${multiAgent.unassignedHighPriorityTargets}.`,
  ];

  const alternativeInterventionRecommendations: string[] = [
    `Position indirect containment lines downwind toward ${windTo} ahead of the ${simulation.metrics.activePerimeterCells}-cell active perimeter.`,
  ];
  if (multiAgent.unassignedHighPriorityTargets > 0) {
    alternativeInterventionRecommendations.push(
      `Reallocate idle high-capacity or aerial units to reduce the ${multiAgent.unassignedHighPriorityTargets} unassigned elevated-risk target(s).`
    );
  }
  if (multiAgent.remainingResourcePct < 45) {
    alternativeInterventionRecommendations.push(
      `Stagger base refill cycles to prevent simultaneous water depletion across active suppression units.`
    );
  }
  alternativeInterventionRecommendations.push(
    `Run a controlled benchmark in Performance Evaluation with alternative ignition or wind seeds before committing to a tactical change.`
  );

  let baselineVsOptimizedExplanation: string;
  if (optimizationAndEvaluation.hasLatestExperiment && optimizationAndEvaluation.latestExperiment) {
    const exp = optimizationAndEvaluation.latestExperiment;
    const bm = exp.baselineMetrics;
    const om = exp.optimizedMetrics;
    baselineVsOptimizedExplanation =
      `Latest controlled run (${exp.id}, ${exp.name}, seed ${exp.seed}, verified isolated: ${exp.controlledConditionsVerified ? 'yes' : 'no'}) ` +
      `yielded verdict "${exp.overallVerdict.replace('_', ' ')}". ` +
      `Baseline (nearest-fire) burned ${bm.totalBurnedAreaHa} ha (active: ${bm.uncontainedActiveFires}, water: ${bm.totalWaterConsumed}, travel: ${bm.totalTravelDistanceKm} km, containment: ${bm.timeToContainmentMin !== null ? `${bm.timeToContainmentMin}m` : 'uncontained'}). ` +
      `Optimised (Hungarian) burned ${om.totalBurnedAreaHa} ha (active: ${om.uncontainedActiveFires}, water: ${om.totalWaterConsumed}, travel: ${om.totalTravelDistanceKm} km, containment: ${om.timeToContainmentMin !== null ? `${om.timeToContainmentMin}m` : 'uncontained'}).`;
  } else {
    baselineVsOptimizedExplanation =
      'No controlled Baseline vs. Optimised experiment is attached. No performance comparison, improvement percentage, or superior strategy claim can be made until an experiment is run in Performance Evaluation.';
  }

  const gridProvNote =
    simulation.gridProvenance?.isExactLiveClientGrid === false
      ? ' Spatial grid arrays reflect a server-side default-seed reconstruction rather than guaranteed live client simulation cells.'
      : '';
  const evalNote = isTrainedRf
    ? ` Predictive outputs come from uncalibrated Random Forest leaf proportions and anchor-weighted scores (datasetClassification=${predictive.datasetClassification ?? 'unknown'}, testCount=${predictive.testCount ?? 'unknown'}).`
    : ' Predictive outputs come from uncalibrated heuristic baseline rules (no ML model loaded).';

  return {
    wildfireSituationAnalysis: situation,
    highRiskRegionExplanations: highRiskExplanations,
    infrastructureThreats,
    resourceDeploymentAssessment,
    alternativeInterventionRecommendations,
    baselineVsOptimizedExplanation,
    uncertaintyAndLimits: `Fallback triggered because: ${reason}. Output was generated by local deterministic threshold rules rather than an Adaption AI model. Terrain, environmental, and simulation data are synthetic/procedurally generated for demonstration on a 64×64 grid and are not validated real-world wildfire predictions or live observations.${evalNote}${gridProvNote}`,
  };
}

export interface ExecuteAdaptionResult {
  ok: boolean;
  logEntry: AdaptionRequestLogEntry;
  errorCode?: AdaptionErrorCode;
  errorMessage?: string;
}

/**
 * Modular server-side client for Adaption AI's official Responses API
 * (`POST https://api.prod.adaptionlabs.ai/api/v1/responses`).
 * Advisory and read-only: never mutates CA simulation, predictive grids, or Hungarian state.
 */
/**
 * Captures a compact, immutable, secret-free snapshot directly from the exact
 * AdaptionWildfireContext dispatched to the model so older log entries remain
 * permanently traceable even after the live simulation advances.
 */
export function buildAdaptionContextSnapshot(
  context: AdaptionWildfireContext
): AdaptionContextSnapshot {
  const windDirectionDeg = context.simulation.environment.windDirectionDeg;
  const windFrom = context.simulation.windConvention?.windFrom ?? compassLabel(windDirectionDeg);
  const windToward =
    context.simulation.windConvention?.windToward ??
    compassLabel((windDirectionDeg + 180) % 360);

  const highestCaSectorMeanRisk =
    context.simulation.sectors.length > 0
      ? Math.max(...context.simulation.sectors.map((s) => s.meanRisk))
      : null;

  const highestPredictiveRegionMeanScore =
    context.predictive.highestRiskRegions.length > 0
      ? Math.max(...context.predictive.highestRiskRegions.map((r) => r.meanScore))
      : null;

  const activeOrEnRouteUnits = context.multiAgent.agents.filter(
    (a) => a.status === 'suppressing' || a.status === 'en_route'
  ).length;
  const idleUnits = context.multiAgent.agents.filter((a) => a.status === 'idle').length;

  const hasLatestExperiment =
    context.optimizationAndEvaluation.hasLatestExperiment &&
    context.optimizationAndEvaluation.latestExperiment !== null;

  return {
    presetId: context.simulation.presetId,
    tick: context.simulation.tick,
    elapsedMinutes: context.simulation.elapsedMinutes,
    burningCells: context.simulation.metrics.burningCells,
    burnedCells: context.simulation.metrics.burnedCells,
    totalAffectedHa: context.simulation.metrics.totalAffectedHa,
    windDirectionDeg,
    windFrom,
    windToward,
    windSpeedKmh: context.simulation.environment.windSpeedKmh,
    humidityPct: context.simulation.environment.humidityPct,
    highestCaSectorMeanRisk,
    highestPredictiveRegionMeanScore,
    predictiveSource: context.predictive.modelSource,
    isTrainedMlModel:
      context.predictive.isTrainedMlModel ??
      context.predictive.modelSource === 'trained_random_forest',
    totalUnits: context.multiAgent.totalUnits,
    activeOrEnRouteUnits,
    idleUnits,
    remainingResourcePct: context.multiAgent.remainingResourcePct,
    waterUnitsConsumed: context.multiAgent.totalResourceConsumption,
    hasLatestExperiment,
    experimentId: hasLatestExperiment
      ? context.optimizationAndEvaluation.latestExperiment!.id
      : null,
    projectedSpreadAvailable: context.simulation.projectedSpreadAvailable === true,
  };
}

export function computeAdaptionPayloadDigest(
  model: string,
  context: AdaptionWildfireContext
): string {
  return sha256Prefix({
    model,
    instructions: buildResponsesInstructions(),
    input: buildResponsesInput(context),
  });
}

export async function executeAdaptionAnalysis(options: {
  context: AdaptionWildfireContext;
  allowFallback: boolean;
}): Promise<ExecuteAdaptionResult> {
  const { context, allowFallback } = options;
  const startedAt = Date.now();
  const requestId = `ADP-${crypto.randomUUID().slice(0, 8).toUpperCase()}`;
  const status = getAdaptionStatus();

  const model = status.configuredModelEnv || DEFAULT_ADAPTION_MODEL;
  const outboundBody = {
    model,
    instructions: buildResponsesInstructions(),
    input: buildResponsesInput(context),
  };
  const digest = sha256Prefix(outboundBody);
  const baseSnapshot = buildAdaptionContextSnapshot(context);

  // Case 1: Adaption AI credentials or endpoint are not configured on the server
  if (!status.configured) {
    const reason = status.statusNote;
    if (allowFallback) {
      const sections = buildDeterministicFallbackSections(context, reason);
      const provenance: AdaptionProvenance = {
        requestId,
        responseId: null,
        providerId: 'adaption_ai',
        status: 'fallback_used',
        isLiveAdaptionResponse: false,
        isFallback: true,
        modelReported: null,
        configuredModelEnv: model,
        endpointHost: status.endpointHost,
        httpStatus: null,
        latencyMs: Date.now() - startedAt,
        tokenUsage: null,
        payloadSha256Prefix: digest,
        timestamp: new Date().toISOString(),
        reason,
        errorCode: 'ADAPTION_NOT_CONFIGURED',
      };
      return {
        ok: true,
        logEntry: {
          id: requestId,
          createdAt: provenance.timestamp,
          focusTopic: context.focusTopic,
          provenance,
          sections,
          contextSnapshot: baseSnapshot,
          errorDetail: null,
        },
      };
    }

    const provenance: AdaptionProvenance = {
      requestId,
      responseId: null,
      providerId: 'adaption_ai',
      status: 'unconfigured',
      isLiveAdaptionResponse: false,
      isFallback: false,
      modelReported: null,
      configuredModelEnv: model,
      endpointHost: status.endpointHost,
      httpStatus: null,
      latencyMs: Date.now() - startedAt,
      tokenUsage: null,
      payloadSha256Prefix: digest,
      timestamp: new Date().toISOString(),
      reason,
      errorCode: 'ADAPTION_NOT_CONFIGURED',
    };
    return {
      ok: false,
      errorCode: 'ADAPTION_NOT_CONFIGURED',
      errorMessage: reason,
      logEntry: {
        id: requestId,
        createdAt: provenance.timestamp,
        focusTopic: context.focusTopic,
        provenance,
        sections: null,
        contextSnapshot: baseSnapshot,
        errorDetail: reason,
      },
    };
  }

  // Case 2: Live authenticated outbound call to Adaption official Responses API
  const endpointCheck = validateEndpointUrl(resolveRawEndpoint());
  const apiKey = resolveApiKey();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), status.timeoutMs);

  try {
    const response = await fetch(endpointCheck.url!, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify(outboundBody),
      signal: controller.signal,
    });

    const rawText = await response.text();
    const latencyMs = Date.now() - startedAt;

    if (!response.ok) {
      const detail = sanitizeUpstreamErrorMessage(rawText);
      const detailSuffix = detail ? ` (${detail})` : '';

      if (response.status === 401 || response.status === 403) {
        throw new AdaptionUpstreamError(
          'ADAPTION_AUTH_FAILED',
          `Adaption AI authentication failed with HTTP ${response.status}. Verify ADAPTION_API_KEY in server secrets.${detailSuffix}`,
          response.status
        );
      }
      if (response.status === 429) {
        throw new AdaptionUpstreamError(
          'ADAPTION_RATE_LIMITED',
          `Adaption AI rate limit reached (HTTP 429). Retry shortly or enable deterministic fallback.${detailSuffix}`,
          response.status
        );
      }
      if (
        (response.status === 400 || response.status === 404 || response.status === 422) &&
        /model/i.test(detail)
      ) {
        throw new AdaptionUpstreamError(
          'ADAPTION_INVALID_MODEL',
          `Adaption AI rejected model "${model}" (HTTP ${response.status})${detailSuffix}.`,
          response.status
        );
      }
      throw new AdaptionUpstreamError(
        'ADAPTION_HTTP_ERROR',
        `Adaption AI Responses API returned HTTP ${response.status}${detailSuffix}.`,
        response.status
      );
    }

    let parsed: Record<string, unknown>;
    try {
      const decoded = JSON.parse(rawText) as unknown;
      if (!decoded || typeof decoded !== 'object' || Array.isArray(decoded)) {
        throw new Error('Root JSON must be an object.');
      }
      parsed = decoded as Record<string, unknown>;
    } catch {
      throw new AdaptionUpstreamError(
        'ADAPTION_INVALID_RESPONSE',
        'Adaption AI returned a non-JSON HTTP response.',
        response.status
      );
    }

    const responseId = asString(parsed.id, 160) || null;
    const modelFromResponse =
      asString(parsed.model, 120) ||
      asString(parsed.modelId, 120) ||
      asString(parsed.modelVersion, 120) ||
      null;
    const tokenUsage = extractTokenUsage(parsed);

    const outputText = extractResponsesOutputText(parsed);
    if (!outputText) {
      throw new AdaptionUpstreamError(
        'ADAPTION_INVALID_RESPONSE',
        'Adaption Responses API payload did not contain output_text or message output content.',
        response.status
      );
    }

    const extracted = extractJsonObject(outputText);
    if (!extracted) {
      throw new AdaptionUpstreamError(
        'ADAPTION_INVALID_RESPONSE',
        'Adaption model output was not valid structured JSON matching AdaptionAnalysisSections.',
        response.status
      );
    }

    const validated = validateAndNormalizeSections(extracted.parsed);
    if (!validated) {
      throw new AdaptionUpstreamError(
        'ADAPTION_INVALID_RESPONSE',
        'Adaption model JSON output was missing one or more required wildfire analysis sections.',
        response.status
      );
    }

    const upstreamIncomplete = parsed.status === 'incomplete';
    const validation = validateAdaptionGrounding(validated.sections, context, {
      truncationWarnings: validated.truncationWarnings,
      upstreamIncomplete,
      extractedFromProse: extracted.extractedFromProse,
    });
    const rawOutputPreview = outputText.slice(0, MAX_RAW_OUTPUT_PREVIEW_CHARS);

    const provenance: AdaptionProvenance = {
      requestId,
      responseId,
      providerId: 'adaption_ai',
      status: 'live_ok',
      isLiveAdaptionResponse: true,
      isFallback: false,
      modelReported: modelFromResponse,
      configuredModelEnv: model,
      endpointHost: endpointCheck.host,
      httpStatus: response.status,
      latencyMs,
      tokenUsage,
      payloadSha256Prefix: digest,
      timestamp: new Date().toISOString(),
      reason:
        validation.status === 'truncated'
          ? 'Authenticated live response received from Adaption AI, but output was truncated/incomplete (see validation warnings).'
          : validation.status === 'passed_with_warnings'
            ? `Authenticated live response received from Adaption AI with ${validation.warnings.filter((w) => w.severity === 'warning').length} grounding warning(s) (original response preserved).`
            : 'Authenticated live response received from Adaption AI Responses API.',
      errorCode: null,
    };

    return {
      ok: true,
      logEntry: {
        id: requestId,
        createdAt: provenance.timestamp,
        focusTopic: context.focusTopic,
        provenance,
        sections: validated.sections,
        validation,
        rawOutputPreview,
        contextSnapshot: baseSnapshot,
        errorDetail: null,
      },
    };
  } catch (err) {
    const latencyMs = Date.now() - startedAt;
    const isAbort = err instanceof Error && err.name === 'AbortError';

    const errorCode: AdaptionErrorCode =
      err instanceof AdaptionUpstreamError
        ? err.code
        : isAbort
          ? 'ADAPTION_TIMEOUT'
          : 'ADAPTION_NETWORK_ERROR';
    const httpStatus = err instanceof AdaptionUpstreamError ? err.httpStatus : null;
    const errReason =
      err instanceof AdaptionUpstreamError
        ? err.message
        : isAbort
          ? `Adaption AI request timed out after ${status.timeoutMs} ms.`
          : err instanceof Error
            ? `Adaption AI network request failed: ${err.message}`
            : 'Adaption AI network request failed due to an unknown error.';

    if (allowFallback) {
      const sections = buildDeterministicFallbackSections(context, errReason);
      const provenance: AdaptionProvenance = {
        requestId,
        responseId: null,
        providerId: 'adaption_ai',
        status: 'fallback_used',
        isLiveAdaptionResponse: false,
        isFallback: true,
        modelReported: null,
        configuredModelEnv: model,
        endpointHost: endpointCheck.host,
        httpStatus,
        latencyMs,
        tokenUsage: null,
        payloadSha256Prefix: digest,
        timestamp: new Date().toISOString(),
        reason: errReason,
        errorCode,
      };
      return {
        ok: true,
        logEntry: {
          id: requestId,
          createdAt: provenance.timestamp,
          focusTopic: context.focusTopic,
          provenance,
          sections,
          contextSnapshot: baseSnapshot,
          errorDetail: errReason,
        },
      };
    }

    const provenance: AdaptionProvenance = {
      requestId,
      responseId: null,
      providerId: 'adaption_ai',
      status: 'failed',
      isLiveAdaptionResponse: false,
      isFallback: false,
      modelReported: null,
      configuredModelEnv: model,
      endpointHost: endpointCheck.host,
      httpStatus,
      latencyMs,
      tokenUsage: null,
      payloadSha256Prefix: digest,
      timestamp: new Date().toISOString(),
      reason: errReason,
      errorCode,
    };
    return {
      ok: false,
      errorCode,
      errorMessage: errReason,
      logEntry: {
        id: requestId,
        createdAt: provenance.timestamp,
        focusTopic: context.focusTopic,
        provenance,
        sections: null,
        contextSnapshot: baseSnapshot,
        errorDetail: errReason,
      },
    };
  } finally {
    clearTimeout(timer);
  }
}
