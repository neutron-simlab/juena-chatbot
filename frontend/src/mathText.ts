// Cleans up the equations in an answer before Markdown reads it.
//
// Models write the same formula in several ways and sometimes forget a "$". The
// repairs here are the ones JüNA already uses (math_rendering.py in juena-core),
// so an old conversation looks the same in both front ends.

import katex from 'katex';
import 'katex/contrib/mhchem'; // chemistry: \ce{D2O}

// KaTeX counts the ring of Å as part of the letter's height, so the exponent of
// \text{Å}^{-1} sits too high. Here Å is upright, as a unit should be, and only
// as tall as a plain A.
const ANGSTROM = '{\\smash{\\text{\\r A}}\\vphantom{\\text{A}}}';

/** Commands scientists use that KaTeX does not know by itself. */
const MACROS = {
  'Å': ANGSTROM,
  '\\AA': ANGSTROM,
  '\\angstrom': ANGSTROM,
  '\\SI': '#1\\,\\mathrm{#2}',
  '\\unit': '\\mathrm{#1}',
  '\\num': '#1',
  '\\sinc': '\\operatorname{sinc}',
  '\\mbox': '\\text{#1}',
  '\\/': '', // a correction of spacing that KaTeX does not need
  '\\label': '\\@secondoftwo{#1}{}', // KaTeX has no cross-references, so a label is dropped
};

/**
 * Draws one formula as HTML, or returns null when it has a mistake.
 *
 * KaTeX escapes its input and blocks links and images by default, so the
 * result is safe to insert into the page.
 */
export function drawFormula(latex: string, centred: boolean): string | null {
  // The documentation of sasmodels and others lines up several lines with "&"
  // without saying so. Their own tools add the frame, so it is added here too.
  for (const attempt of [latex, `\\begin{aligned}${latex}\\end{aligned}`]) {
    try {
      return katex.renderToString(attempt, { displayMode: centred, macros: { ...MACROS }, maxSize: 20, strict: 'ignore' });
    } catch { /* not readable this way */ }
  }
  return null;
}

const STRONG_COMMANDS = new Set(`alpha approx beta cdot chi cos delta Delta displaystyle dfrac epsilon eta exp
  frac gamma Gamma geq hbar hslash infty int iota kappa lambda Lambda left leq lim log mu nabla neq nu Omega
  omega oint partial phi Phi pi Pi prod psi Psi rho right sigma Sigma sin sqrt sum tan tau theta Theta tfrac
  varphi vartheta xi Xi zeta`.split(/\s+/));

const CODE = /(```[\s\S]*?```|(?<!`)``(?!`)[\s\S]*?``|(?<!`)`(?!`)[^`]*`)/;
const BLOCK = /((?<!\\)\$\$[\s\S]+?(?<!\\)\$\$)/;
const INLINE = /((?<!\\)\$(?!\$).+?(?<!\\)\$)/;

const strongCommands = (text: string) => [...text.matchAll(/\\([A-Za-z]+)/g)].filter(match => STRONG_COMMANDS.has(match[1]));

function looksLikeEquation(text: string) {
  const commands = strongCommands(text).length;
  return text.startsWith('\\') && (commands >= 2 || (commands === 1 && /[{}_^=]/.test(text)));
}

/** Adds a "$" the model forgot: `\frac{a}{b}$` becomes `$\frac{a}{b}$`. */
function addMissingDollar(line: string) {
  const [, prefix = '', body] = line.match(/^(\s*(?:[-*+]|\d+\.)\s+)?(.*)$/)!;
  const start = strongCommands(body)[0]?.index;
  if (start === undefined || !looksLikeEquation(body.slice(start).trim())) return line;
  const dollars = [...body.matchAll(/(?<!\\)\$/g)];
  if (dollars.length === 1) return prefix + (dollars[0].index <= start ? `${body}$` : `${body.slice(0, start)}$${body.slice(start)}`);
  return !dollars.length && start === 0 ? `${prefix}$${body}$` : line;
}

/** Wraps a bare piece that continues the formula next to it: `$a$ = \frac{b}{c}`. */
function wrapNeighbours(line: string) {
  const parts = line.split(INLINE);
  if (parts.length === 1) return line;
  return parts.map((part, index) => {
    if (index % 2 || !strongCommands(part).length || /(?<!\\)\b[A-Za-z]{2,}\b/.test(part)) return part;
    const [, before, formula, mark = '', after] = part.match(/^(\s*)(.*?)([.,;:])?(\s*)$/)!;
    return `${before}$${formula}$${mark}${after}`;
  }).join('');
}

/** Wraps chemistry written outside a formula: `\ce{D2O}`. */
const wrapChemistry = (line: string) => line.split(INLINE).map((part, index) =>
  index % 2 ? part : part.replace(/\\ce\{(?:[^{}]|\{[^{}]*\})*\}/g, formula => `$${formula}$`)).join('');

/** Moves a comma into the formula before it: `$x$,` becomes `$x,$`. Otherwise it can wrap to the next line alone. */
const holdPunctuation = (line: string) => line.replace(new RegExp(`${INLINE.source}([.,;:!?)])`, 'g'),
  (_match, formula: string, mark: string) => `${formula.slice(0, -1)}${mark === ':' ? '{:}' : mark}$`);

/**
 * A "|" ends a table cell even inside a formula, so `$|A|^2$` in a table falls apart.
 * KaTeX draws `\vert` as the same bar. A "\|" stays: it is a double bar.
 */
const keepBarsInCells = (line: string) => !line.trimStart().startsWith('|') ? line
  : line.split(INLINE).map((part, index) => index % 2 ? part.replace(/(?<!\\)\|/g, '\\vert ') : part).join('');

/** Puts a centred formula on lines of its own. Markdown otherwise draws it small, or loses its first line. */
function ownLines(text: string) {
  return text.replace(new RegExp(BLOCK, 'g'), (block: string, _group: string, at: number) => {
    const line = text.slice(text.lastIndexOf('\n', at - 1) + 1, at);
    if (line.trimStart().startsWith('|')) return block; // a table row has to stay one line
    const marker = line.match(/^\s*(?:(?:[-*+]|\d+\.)\s+)?/)![0]; // stay inside a list item
    const indent = ' '.repeat(marker.length);
    const formula = block.slice(2, -2).split('\n').map(row => row.trim()).filter(Boolean);
    const rest = text.slice(at + block.length).split('\n', 1)[0];
    return (line === marker ? '' : `\n${indent}`) + ['$$', ...formula, '$$'].join(`\n${indent}`) + (rest.trim() ? `\n${indent}` : '');
  });
}

const COMPLETE = /```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\\begin\{(\w+\*?)\}[\s\S]+?\\end\{\1\}|\$[^$\n]+\$|\\[\\$]/g;
const OPEN = /```[\s\S]*|(?:\$\$|\\\[|\\begin\{)(?:(?!\n\s*\n)[\s\S])*$|(?:\$|\\\(|\\)[^\n]*$/;

/** Leaves out the formula still being written. A missing end is forgiven after the line, or the paragraph if centred. */
function hideUnfinished(text: string) {
  const open = text.replace(COMPLETE, match => ' '.repeat(match.length)).match(OPEN);
  return open && !open[0].startsWith('```') ? text.slice(0, open.index) : text;
}

const BARE_ENVIRONMENT = /\\begin\{((?:equation|align|alignat|gather)\*?)\}[\s\S]+?\\end\{\1\}/g;
const outsideBlocks = (text: string, change: (piece: string) => string) =>
  text.split(BLOCK).map((piece, index) => index % 2 ? piece : change(piece)).join('');

export function prepareMath(text: string, stillWriting = false) {
  return (stillWriting ? hideUnfinished(text) : text).split(CODE).map((part, index) => {
    if (index % 2) return part;
    const dollars = part
      .replace(/\\\((.+?)\\\)/gs, (_match, formula: string) => `$${formula}$`)
      .replace(/\\\[(.+?)\\\]/gs, (_match, formula: string) => `$$${formula}$$`);
    const wrapped = outsideBlocks(dollars, piece => piece.replace(BARE_ENVIRONMENT, block => `$$${block}$$`));
    return ownLines(outsideBlocks(wrapped, piece => piece.split('\n').map(line => keepBarsInCells(holdPunctuation(wrapChemistry(wrapNeighbours(addMissingDollar(line)))))).join('\n')));
  }).join('');
}
