// Text with formulas, code and tables. Loaded only when a conversation is
// opened, because the formula code is larger than the rest of the page.

import { isValidElement, memo, useMemo, useRef, useState, type ReactNode } from 'react';
import 'katex/dist/katex.min.css';
import 'katex/contrib/copy-tex'; // selecting and copying text gives LaTeX, not loose symbols
import '@fontsource/ibm-plex-mono/latin-400.css';
import Markdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import { Check, Copy } from 'lucide-react';
import { drawFormula, prepareMath } from './mathText';

function CopyButton({ text, label, iconOnly }: { text: () => string; label: string; iconOnly?: boolean }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(text());
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };
  return <button type="button" className={`${iconOnly ? 'icon-button' : 'button small'} copy`} aria-label={copied ? 'Copied' : label} title={iconOnly ? label : undefined} onClick={() => void copy()}>
    {copied ? <Check aria-hidden /> : <Copy aria-hidden />}{!iconOnly && (copied ? 'Copied' : 'Copy')}
  </button>;
}

/** One formula. "memo" keeps it as it is while the text around it grows, so many formulas stay fast. */
const Formula = memo(function Formula({ latex, centred = false }: { latex: string; centred?: boolean }) {
  const html = useMemo(() => drawFormula(latex, centred), [latex, centred]);
  if (html === null) return <code className="broken-formula" title="This formula has a mistake, so its LaTeX source is shown.">{latex}</code>;
  if (!centred) return <span dangerouslySetInnerHTML={{ __html: html }} />;
  return <div className="formula">
    <div dangerouslySetInnerHTML={{ __html: html }} />
    <CopyButton iconOnly label="Copy formula as LaTeX" text={() => latex} />
  </div>;
});

function CodeBlock({ children }: { children?: ReactNode }) {
  const block = useRef<HTMLPreElement>(null);
  return <div className="code">
    <CopyButton label="Copy code" text={() => block.current!.innerText} />
    <pre ref={block} tabIndex={0}>{children}</pre>
  </div>;
}

// Markdown hands over a formula as code with the class "language-math".
const isFormula = (className?: string) => !!className?.includes('language-math');
const COMPONENTS: Components = {
  pre: ({ children }) => isValidElement<{ className?: string }>(children) && isFormula(children.props.className) ? children : <CodeBlock>{children}</CodeBlock>,
  code: ({ className, children }) => isFormula(className)
    ? <Formula latex={String(children).trim()} centred={!className!.includes('math-inline')} />
    : <code className={className}>{children}</code>,
  table: ({ children }) => <div className="table" role="region" aria-label="Table" tabIndex={0}><table>{children}</table></div>,
  // Addresses that lead nowhere, such as "sandbox:/plot.png", have been emptied by react-markdown.
  a: ({ href, children }) => href ? <a href={href} target="_blank" rel="noreferrer">{children}</a> : <>{children}</>,
  // Plots come as files of the conversation. A picture from elsewhere would tell
  // that site who reads the answer, so it is only a link.
  img: ({ src, alt }) => src ? <a href={src} target="_blank" rel="noreferrer">{alt || src}</a> : null,
};

/**
 * Lets the headings of an answer start at level three, below the two levels of
 * the page. Screen readers use the levels as a table of contents, and some
 * answers start with "#", others with "###".
 */
const levelHeadings = () => (tree: { children: { type: string; depth?: number }[] }) => {
  const headings = tree.children.filter(node => node.type === 'heading');
  const first = Math.min(...headings.map(node => node.depth!));
  for (const heading of headings) heading.depth = Math.min(6, heading.depth! - first + 3);
};

/** Old answers sometimes hold a whole picture as letters, millions of them. */
const dropEmbeddedPictures = (text: string) => text.replace(/(?:!\[[^\]\n]*\]\(\s*)?data:image\/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]*\)?/gi, '');

export const RichText = memo(function RichText({ text, stillWriting }: { text: string; stillWriting?: boolean }) {
  return <Markdown remarkPlugins={[remarkGfm, remarkMath, levelHeadings]} components={COMPONENTS}>{prepareMath(dropEmbeddedPictures(text), stillWriting)}</Markdown>;
});

/** One line that may hold `code`, such as the name of a step. */
export const ShortText = memo(function ShortText({ text }: { text: string }) {
  return <Markdown allowedElements={['code']} unwrapDisallowed>{text}</Markdown>;
});

/** Text exactly as typed, except that its formulas are drawn. */
export const WithFormulas = memo(function WithFormulas({ text }: { text: string }) {
  return prepareMath(text).split(/(\$\$[\s\S]+?\$\$|\$(?=\S)[^$\n]+(?<=\S)\$(?![\dA-Za-z]))/).map((part, index) => {
    if (index % 2 === 0) return part;
    const centred = part.startsWith('$$');
    return <Formula key={index} latex={part.replace(/^\$+|\$+$/g, '').trim()} centred={centred} />;
  });
});
