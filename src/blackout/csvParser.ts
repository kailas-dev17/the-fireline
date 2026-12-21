import type { BlackoutFilename, BlackoutIssue } from './types.ts';

export interface ParsedCsvRow {
  rowNumber: number; // 1-indexed line number in source file (header is line 1)
  values: string[];
  record: Record<string, string>;
}

export interface StrictCsvParseResult {
  headers: string[];
  rows: ParsedCsvRow[];
  issues: BlackoutIssue[];
}

/**
 * Strict RFC-4180 CSV parser designed for THE BLACKOUT datasets.
 * Handles UTF-8 BOM, CRLF/LF/CR endings, quoted fields, and escaped double quotes (`""`),
 * while preserving exact 1-indexed source row numbers and reporting malformed syntax
 * (unclosed quotes, column count mismatches) instead of silently discarding rows.
 */
export function parseStrictCsv(
  text: string,
  filename: BlackoutFilename,
  requiredHeaders: readonly string[]
): StrictCsvParseResult {
  const issues: BlackoutIssue[] = [];
  const clean = text.replace(/^\uFEFF/, '');

  const physicalRows: Array<{ rowNumber: number; values: string[] }> = [];
  let currentRow: string[] = [];
  let currentCell = '';
  let inQuotes = false;
  let lineNumber = 1;
  let rowStartLine = 1;

  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    const next = clean[i + 1];

    if (inQuotes) {
      if (ch === '"' && next === '"') {
        currentCell += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        if (ch === '\r') {
          if (next === '\n') i++;
          lineNumber++;
          currentCell += '\n';
        } else if (ch === '\n') {
          lineNumber++;
          currentCell += '\n';
        } else {
          currentCell += ch;
        }
      }
      continue;
    }

    if (ch === '"') {
      if (currentCell.trim().length > 0) {
        issues.push({
          code: 'csv_parse_error',
          severity: 'error',
          file: filename,
          row: rowStartLine,
          field: null,
          scenarioId: null,
          message: `Unexpected quote character inside unquoted field in ${filename} at line ${rowStartLine}.`,
          rawValue: currentCell,
        });
      }
      inQuotes = true;
    } else if (ch === ',') {
      currentRow.push(currentCell.trim());
      currentCell = '';
    } else if (ch === '\r' || ch === '\n') {
      if (ch === '\r' && next === '\n') i++;
      currentRow.push(currentCell.trim());
      if (currentRow.some((v) => v.length > 0)) {
        physicalRows.push({ rowNumber: rowStartLine, values: currentRow });
      }
      currentRow = [];
      currentCell = '';
      lineNumber++;
      rowStartLine = lineNumber;
    } else {
      currentCell += ch;
    }
  }

  if (inQuotes) {
    issues.push({
      code: 'csv_parse_error',
      severity: 'error',
      file: filename,
      row: rowStartLine,
      field: null,
      scenarioId: null,
      message: `Unclosed quoted field in ${filename} starting at line ${rowStartLine}.`,
      rawValue: currentCell.slice(0, 80),
    });
  }

  currentRow.push(currentCell.trim());
  if (currentRow.some((v) => v.length > 0)) {
    physicalRows.push({ rowNumber: rowStartLine, values: currentRow });
  }

  if (physicalRows.length === 0) {
    issues.push({
      code: 'missing_required_header',
      severity: 'error',
      file: filename,
      row: 0,
      field: null,
      scenarioId: null,
      message: `File ${filename} is empty; expected headers: ${requiredHeaders.join(', ')}.`,
    });
    return { headers: [], rows: [], issues };
  }

  const headers = physicalRows[0].values.map((h) => h.trim().toLowerCase());
  const headerSet = new Set(headers);

  for (const req of requiredHeaders) {
    if (!headerSet.has(req)) {
      issues.push({
        code: 'missing_required_header',
        severity: 'error',
        file: filename,
        row: physicalRows[0].rowNumber,
        field: req,
        scenarioId: null,
        message: `Missing required header "${req}" in ${filename} (line ${physicalRows[0].rowNumber}).`,
      });
    }
  }

  const rows: ParsedCsvRow[] = physicalRows.slice(1).map((entry) => {
    if (entry.values.length !== headers.length) {
      issues.push({
        code: 'column_count_mismatch',
        severity: 'error',
        file: filename,
        row: entry.rowNumber,
        field: null,
        scenarioId: null,
        message: `Column count mismatch in ${filename} line ${entry.rowNumber}: expected ${headers.length}, got ${entry.values.length}.`,
      });
    }
    const record: Record<string, string> = {};
    for (let c = 0; c < headers.length; c++) {
      record[headers[c]] = entry.values[c] ?? '';
    }
    return {
      rowNumber: entry.rowNumber,
      values: entry.values,
      record,
    };
  });

  return { headers, rows, issues };
}

export function isMissingCell(raw: string | undefined): boolean {
  if (raw === undefined) return true;
  const trimmed = raw.trim();
  return trimmed === '' || /^(na|n\/a|null|none|nan|--)$/i.test(trimmed);
}

export function parseStrictFiniteNumber(raw: string | undefined): {
  value: number | null;
  missing: boolean;
  invalid: boolean;
} {
  if (isMissingCell(raw)) return { value: null, missing: true, invalid: false };
  const trimmed = raw!.trim();
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(trimmed)) {
    return { value: null, missing: false, invalid: true };
  }
  const num = Number(trimmed);
  if (!Number.isFinite(num)) {
    return { value: null, missing: false, invalid: true };
  }
  return { value: num, missing: false, invalid: false };
}

export function parseStrictInteger(raw: string | undefined): {
  value: number | null;
  missing: boolean;
  invalid: boolean;
} {
  const num = parseStrictFiniteNumber(raw);
  if (num.missing || num.invalid || num.value === null) return num;
  if (!Number.isInteger(num.value)) {
    return { value: null, missing: false, invalid: true };
  }
  return { value: num.value, missing: false, invalid: false };
}
