// src/lyrics/cleanup.ts
// "Clean Up" in the lyrics editor: lyrics copied from a website or an .lrc file -> the text the parser reads. Headings become [Section] headers,
// "x2" and "(Repeat chorus)" are written out, timestamps and the website's own words go, credits become comments, and typographic characters
// become plain ones. What it is not sure about stays as it is. No node imports: the browser loads this module.
import { hasJapaneseScript } from './kana.ts';
import { scanLyricsText, splitSectionHeader } from './scan.ts';

export interface CleanupChange {
  /** 0-based line of the cleaned text where the change is. */
  lineNo: number;
  before: string;
  /** What the line became: nothing when it was removed, several lines when a repeat was written out. */
  after: string[];
  why: string;
}

export interface Cleanup {
  text: string;
  changes: CleanupChange[];
}

const NAME = '(?:pre[- ]?chorus|post[- ]?chorus|chorus|verse|bridge|intro|outro|hook|refrain|interlude|instrumental|solo|break(?:down)?|coda|大サビ|サビ|[ABCＡＢＣ]メロ|間奏|イントロ|アウトロ)';
const NUMBER = '(?:\\s*\\d{1,2})?';
const TIMES = '(?:[x×✕]\\s*(\\d)|(\\d)\\s*[x×✕])';
/** "Chorus:", "Verse 2: first words of it", "(Bridge)". */
const HEADING = new RegExp(`^(?:\\((${NAME}${NUMBER})\\)|(${NAME}${NUMBER}))\\s*(:|：)?\\s*(.*)$`, 'i');
/** Without a colon only these are surely headings ("Hook" alone or "(break)" may be sung). */
const SURE_HEADING = new RegExp(`^(?:pre[- ]?chorus|post[- ]?chorus|chorus|verse|bridge|intro|outro|interlude|instrumental|大サビ|サビ|[ABCＡＢＣ]メロ|間奏|イントロ|アウトロ)${NUMBER}$`, 'i');
const REPEAT_SECTION = new RegExp(`^[([]?\\s*repeat\\s+(?:the\\s+)?(${NAME}${NUMBER})\\s*(?:${TIMES}|[([]\\s*${TIMES}\\s*[)\\]])?\\s*[)\\]]?[.!]?$`, 'i');
/** "x2", "(x2)", "[2x]", "(repeat)", "(repeat x3)" at the end of a line, or alone on it. */
const REPEAT_END = new RegExp(`(?:^|\\s+)(?:[([]\\s*(?:repeat\\s*)?${TIMES}\\s*[)\\]]|${TIMES}|[([]\\s*repeat\\s*[)\\]])$`, 'i');
const MAX_TIMES = 8;

const TIMESTAMPS = /^(?:\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]\s*)+|<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>\s*/g;
const LRC_TAG = /^\[(?:ar|al|ti|au|by|re|ve|length|offset|la|id):.*\]$/i;
const WEBSITE = /^(?:\d+\s*contributors?\b.*|you might also like|see .+ live|get tickets as low as .*|submit corrections|lyrics (?:provided|powered|licensed) by .*|.*lyrics © .*)$/i;
/** These near the start or the end of the text only: a song may sing them. */
const WEBSITE_EDGE = /^(?:translations|\d*\s*embed)$/i;
const WORK = '(?:lyrics|words|music|written|produced|composed|arranged|performed|recorded|mixed|mastered)';
const CREDIT = new RegExp(
  `^(?:${WORK}(?:\\s*(?:,|&|and)\\s*${WORK})*\\s*(?:by\\s+(.)|[:：])|(?:songwriters?|writers?|producers?|composers?|lyricists?|arrangers?|artists?|album|released?|label|source|genre|vocals?)\\s*[:：]|(?:作詞|作曲|編曲|歌詞|唄|歌)[^\\s:：]*\\s*[:：])`,
  'i'
);
/** "Music by Jane" names somebody; "music by the river" is sung. */
const isCredit = (line: string): boolean => {
  const m = CREDIT.exec(line);
  return m !== null && (m[1] === undefined || m[1] !== m[1].toLowerCase() || m[1] === m[1].toUpperCase());
};
const LINK_OR_RIGHTS = /https?:\/\/|www\.|[©℗]/i;
const CREDIT_LINES = 6;

const times = (m: RegExpMatchArray, from: number): number => {
  const given = m.slice(from).find((v) => v !== undefined && /^\d$/.test(v));
  return given === undefined ? 2 : Math.max(1, Math.min(MAX_TIMES, Number(given)));
};

/** Typographic characters as plain ones. A dash between words is a space: the parser reads "down—the" as one word. */
function plainCharacters(line: string): string {
  let t = line
    .replace(/[\u200b-\u200d\u2060\ufeff]/g, '')
    .replace(/[\u00a0\u2000-\u200a\u202f\u3000]/g, ' ')
    .replace(/（/g, '(')
    .replace(/）/g, ')')
    .replace(/[♪♫♬♩★☆※]/g, ' ');
  // The converter reads Japanese punctuation itself.
  if (!hasJapaneseScript(t)) {
    t = t
      .replace(/[\u2018\u2019\u02bc\u00b4`]/g, "'")
      .replace(/[\u201c\u201d\u201e\u00ab\u00bb]/g, '"')
      .replace(/…/g, '...')
      .replace(/\s*(?:[\u2012-\u2015]|--+)\s*/g, ' ');
  }
  return t.replace(/[ \t]+/g, ' ').trim();
}

/** Words without a letter or a digit ("-", "*", "...") cannot be sung; "&" can. The `{phones}` of a word are left alone. */
function withoutSymbols(line: string, language: 'en' | 'ja'): string {
  const said = language === 'en' ? line.replace(/(^|\s)&(?=\s|$)/g, '$1and') : line;
  return (said.match(/(?:[^\s{]|\{[^}]*\})+/g) ?? []).filter((w) => /[\p{L}\p{N}]/u.test(w)).join(' ');
}

/** Cleans a lyrics text. `changes` is empty, and `text` the same, when there is nothing to do. */
export function cleanPastedLyrics(text: string, language: 'en' | 'ja'): Cleanup {
  const raws = text.split('\n').map((l) => (l.endsWith('\r') ? l.slice(0, -1) : l));
  const filled = raws.flatMap((l, i) => (l.trim() === '' ? [] : [i]));
  const nearEdge = new Set([...filled.slice(0, CREDIT_LINES), ...filled.slice(-CREDIT_LINES)]);
  const out: string[] = [];
  const changes: CleanupChange[] = [];

  /** The first stanza of `out` from line `from` on, before the next header. */
  const stanzaFrom = (from: number): string[] => {
    const body: string[] = [];
    for (const l of scanLyricsText(out.slice(from).join('\n'))) {
      if (l.kind === 'section' || (l.kind === 'blank' && body.length > 0)) break;
      if (l.kind === 'lyric') body.push(out[from + l.lineNo]!);
    }
    return body;
  };
  /** The lines of the stanza that ends `out`. */
  const lastStanza = (): string[] => {
    const kinds = scanLyricsText(out.join('\n'));
    let to = out.length;
    while (to > 0 && kinds[to - 1]!.kind === 'blank') to--;
    let from = to;
    while (from > 0 && kinds[from - 1]!.kind === 'lyric') from--;
    return out.slice(from, to);
  };
  /** The header of a "[Chorus x2]": its stanza is written again when it ends. */
  let again: { header: string; before: string; from: number; count: number } | null = null;
  const endStanza = () => {
    if (!again) return;
    const { header, before, from, count } = again;
    const body = stanzaFrom(from);
    if (body.length === 0) return;
    again = null;
    const added = Array.from({ length: count - 1 }, () => ['', header, ...body]).flat();
    changes.push({ lineNo: out.length + 1, before, after: added.slice(1), why: 'repeat written out' });
    out.push(...added);
  };

  raws.forEach((raw, i) => {
    const before = raw.trim().replace(/\s+/g, ' ');
    const keep = () => void out.push(raw);
    const change = (after: string[], why: string) => {
      changes.push({ lineNo: out.length, before, after, why });
      out.push(...after);
    };
    if (before === '') endStanza();
    if (before === '' || before.startsWith('#') || /^@pron\b/i.test(before)) return keep();

    if (LRC_TAG.test(before)) return change([], 'file tag');
    let t = before.replace(TIMESTAMPS, '').trim();
    let why = t === before ? '' : 'timestamp';
    if (t === '') return change([], why);
    if (WEBSITE.test(t) || (nearEdge.has(i) && WEBSITE_EDGE.test(t)) || (i === filled[0] && /\S\s*lyrics$/i.test(t))) return change([], 'website text');
    const site = t.replace(/^you might also like\s*/i, '').replace(i === filled.at(-1) ? /\d*embed$/i : /$^/, '').trim();
    if (site !== t) [t, why] = [site, 'website text'];
    if (LINK_OR_RIGHTS.test(t) || (nearEdge.has(i) && isCredit(t))) return change([`# ${t}`], 'credit');

    const plain = plainCharacters(t);
    if (plain !== t) [t, why] = [plain, why || 'characters'];
    const bracketed = /^[【［〔](.+)[】］〕]$/.exec(t);
    if (bracketed) [t, why] = [`[${bracketed[1]!.trim()}]`, 'heading'];

    const section = REPEAT_SECTION.exec(t);
    if (section) {
      const name = section[1]!.trim().toLowerCase();
      const headers = scanLyricsText(out.join('\n')).flatMap((l) => (l.kind === 'section' ? [l] : []));
      const same = headers.find((h) => h.name.toLowerCase() === name) ?? headers.find((h) => h.name.toLowerCase().startsWith(name));
      const body = same ? stanzaFrom(same.lineNo + 1) : [];
      // Which lines are meant is not known: kept for the user to see, but not sung.
      if (!same || body.length === 0) return change([`# ${t}`], 'repeat of a section that is not here');
      endStanza();
      const copies = Array.from({ length: section.slice(2).some((v) => v !== undefined) ? times(section, 2) : 1 }, () => [`[${same.name}]`, ...body]);
      return change(copies.flatMap((c, k) => (k === 0 ? c : ['', ...c])), 'repeat written out');
    }

    // "[Chorus x2]", "[Chorus] x2", "[Chorus] (x2)".
    const inside = /^\[(.+?)\s*\]$/.exec(t);
    const inHeader = inside ? REPEAT_END.exec(inside[1]!) : null;
    const afterHeader = !inHeader && t.startsWith('[') ? REPEAT_END.exec(t) : null;
    const counted = inHeader ? `[${inside![1]!.slice(0, inHeader.index).trim()}]` : afterHeader ? t.slice(0, afterHeader.index).trim() : null;
    if (counted !== null && counted !== '[]' && splitSectionHeader(counted) !== null) {
      endStanza();
      change([counted], 'heading');
      again = { header: counted, before, from: out.length, count: times((inHeader ?? afterHeader)!, 1) };
      return;
    }
    if (splitSectionHeader(t) !== null) {
      endStanza();
      return t === before ? keep() : change([t], why);
    }

    const h = HEADING.exec(t);
    if (h) {
      const name = (h[1] ?? h[2])!.trim();
      const rest = withoutSymbols(h[4]!, language);
      const count = REPEAT_END.exec(rest);
      const words = count ? rest.slice(0, count.index).trim() : rest;
      if (h[3] !== undefined || (words === '' && SURE_HEADING.test(name))) {
        endStanza();
        const header = `[${name[0]!.toUpperCase()}${name.slice(1)}]`;
        change(words === '' ? [header] : [header, words], 'heading');
        if (count) again = { header, before, from: out.length - (words === '' ? 0 : 1), count: times(count, 1) };
        return;
      }
    }

    const repeat = REPEAT_END.exec(t);
    if (repeat) {
      const words = withoutSymbols(t.slice(0, repeat.index), language);
      const count = times(repeat, 1);
      if (words !== '') return change(Array.from({ length: count }, () => words), 'repeat written out');
      const stanza = lastStanza();
      if (stanza.length > 0) return change(Array.from({ length: count - 1 }, () => ['', ...stanza]).flat(), 'repeat written out');
    }

    const sung = withoutSymbols(t, language);
    if (sung === before) return keep();
    change(sung === '' ? [] : [sung], why || 'characters');
  });
  endStanza();
  return changes.length === 0 ? { text, changes } : { text: out.join('\n'), changes };
}
