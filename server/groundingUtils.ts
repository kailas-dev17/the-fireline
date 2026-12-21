/**
 * Shared sentence-level negation and numeric token utilities for lightweight
 * non-blocking grounding validation across AI pathways.
 */

export function parseNumericToken(raw: string): number {
  return Number(raw.replace(/,/g, ''));
}

export function isNegatedPrefix(text: string, index: number): boolean {
  const prefix = text.slice(Math.max(0, index - 85), index).toLowerCase();
  return /\b(?:no|not|never|cannot|can't|neither|nor|without|avoid|unable to|zero|lack(?:s|ing)?|absent|missing|unavailable|non-ml|uncalibrated|rather than|instead of|must not|do not|don't|should not)\b/.test(
    prefix
  );
}

export function splitSentences(text: string): string[] {
  return text
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
}

export function findUnnegatedSentenceMatch(
  texts: string[],
  pattern: RegExp
): string | null {
  for (const block of texts) {
    for (const sentence of splitSentences(block)) {
      const flags = pattern.flags.includes('g') ? pattern.flags : `${pattern.flags}g`;
      const re = new RegExp(pattern.source, flags);
      let m: RegExpExecArray | null;
      while ((m = re.exec(sentence)) !== null) {
        if (!isNegatedPrefix(sentence, m.index)) {
          return m[0].trim();
        }
      }
    }
  }
  return null;
}
