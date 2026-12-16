// The examples are the ones juena-core tests its own repairs with
// (test_math_rendering.py), so old conversations look the same in both pages.

import katex from 'katex';
import { expect, test } from 'vitest';
import { drawFormula, prepareMath } from '../../src/mathText';

const raw = String.raw;

test.each([
  ['round brackets', raw`Equation: \(a^2+b^2=c^2\)`, raw`Equation: $a^2+b^2=c^2$`],
  ['square brackets', raw`Equation:\[a^2+b^2=c^2\]Done`, 'Equation:\n$$\na^2+b^2=c^2\n$$\nDone'],
  ['dollars stay', 'Inline $x^2$ and block $$\ny=x+1\n$$', 'Inline $x^2$ and block \n$$\ny=x+1\n$$'],
  ['code stays', 'Inline \\(x\\) and `\\(y\\)`\n```tex\n\\[z\\]\n```', 'Inline $x$ and `\\(y\\)`\n```tex\n\\[z\\]\n```'],
  ['brackets without an end stay', raw`Broken inline \(x^2 + y^2 and broken block \[z^2`, raw`Broken inline \(x^2 + y^2 and broken block \[z^2`],
  ['a missing first dollar', raw`1. \frac{4\pi R^{3}}{3},\frac{j_{1}(qR)}{qR}$`, raw`1. $\frac{4\pi R^{3}}{3},\frac{j_{1}(qR)}{qR}$`],
  ['a missing last dollar', raw`2. $\displaystyle \frac{d\sigma}{d\Omega}= \left(\frac{\mu R^{3}}{3\hbar^{2}}\right)^{2}`,
    raw`2. $\displaystyle \frac{d\sigma}{d\Omega}= \left(\frac{\mu R^{3}}{3\hbar^{2}}\right)^{2}$`],
  ['a bare formula on its line', raw`\frac{a}{b}`, raw`$\frac{a}{b}$`],
  ['a command named in a sentence', raw`Use \frac in LaTeX when formatting fractions.`, raw`Use \frac in LaTeX when formatting fractions.`],
  ['a sentence starting with a command', raw`\frac is a LaTeX command for fractions.`, raw`\frac is a LaTeX command for fractions.`],
  ['a complete formula in a list', raw`1. $\psi(\mathbf{r}) = e^{i\mathbf{k}_i\cdot\mathbf{r}} + \int d^3r'\, G(\mathbf{r},\mathbf{r}')$`,
    raw`1. $\psi(\mathbf{r}) = e^{i\mathbf{k}_i\cdot\mathbf{r}} + \int d^3r'\, G(\mathbf{r},\mathbf{r}')$`],
  ['the rest of a formula after its dollar', raw`2. $\frac{d\sigma}{d\Omega}=|f|^{2}$ = \left(\frac{m}{2\pi\hbar^{2}}\right)^{2}.`,
    raw`2. $\frac{d\sigma}{d\Omega}=|f|^{2}$ $= \left(\frac{m}{2\pi\hbar^{2}}\right)^{2}.$`],
  ['a centred formula keeps its lines', 'mean\n\\[\nI=\\frac{a}{b},\\qquad\n\\sigma^2=\\frac{1}{\\sum_k 1} .\n\\]\nIf', 'mean\n$$\nI=\\frac{a}{b},\\qquad\n\\sigma^2=\\frac{1}{\\sum_k 1} .\n$$\nIf'],
  ['a bare formula after a centred one', '$$\n\\sigma^2 = \\frac{1}{N}\n$$\n\\frac{a}{b}', '$$\n\\sigma^2 = \\frac{1}{N}\n$$\n$\\frac{a}{b}$'],
  ['chemistry outside a formula', raw`Dissolve it in \ce{D2O} first.`, raw`Dissolve it in $\ce{D2O}$ first.`],
  // From a real answer: the bars ended the table cell
  ['a bar in a formula in a table', raw`| **Intermediate** | full $|A(q)|^2$ | $\|x\|$ |`, raw`| **Intermediate** | full $\vert A(q)\vert ^2$ | $\|x\|$ |`],
  ['a bar in a formula outside a table', raw`The amplitude $|A(q)|^2$ is real.`, raw`The amplitude $|A(q)|^2$ is real.`],
])('%s', (_name, text, expected) => {
  expect(prepareMath(text)).toBe(expected);
});

test('a formula being written stays hidden until it is complete', () => {
  expect(prepareMath(raw`The intensity $I(q) = \frac{1`, true)).toBe('The intensity ');
  expect(prepareMath('The sum\n$$\n\\sum_k', true)).toBe('The sum\n');
  expect(prepareMath('It costs $5.\n\nNext paragraph', true)).toBe('It costs $5.\n\nNext paragraph');
});

test('a whole answer is prepared quickly', () => {
  const answer = raw`The width $\sigma$ follows from \(q = \frac{4\pi}{\lambda}\sin\theta\).` + '\n\n$$\nI = \\int_0^\\infty P(q) \\, dq\n$$\n\n';
  const start = performance.now();
  expect(() => katex.renderToString('x')).not.toThrow();
  prepareMath(answer.repeat(400));
  expect(performance.now() - start).toBeLessThan(500);
});

test.each([
  ['chemistry', raw`\rho_{\ce{D2O}}`],
  ['units', raw`\SI{6.36}{\angstrom^{-2}}`],
  // From the documentation of sasmodels (fcc_paracrystal.py and genmodel.py)
  ['lines lined up without a frame', raw`V_u &= |(\vec{a_1}\times \vec{a_2})\cdot\vec{a_3}| \\ &=a^3/4`],
  ['a spacing correction', raw`Q \/(\AA^{-1})`],
])('draws %s', (_, latex) => expect(drawFormula(latex, true)).toContain('class="katex-display"'));

test.each([raw`\text{Å}^{-1}`, raw`\mathrm{Å}^{-1}`, raw`Å^{-1}`, raw`\text{\AA}^{-1}`, raw`\angstrom^{-1}`])(
  'puts the exponent of %s as high as that of A', latex => {
    const exponentHeight = (formula: string) => drawFormula(formula, false)!.match(/msupsub.*?top:(-?[\d.]+)em/)![1];
    expect(exponentHeight(latex)).toBe(exponentHeight(raw`\text{A}^{-1}`));
  });

test('reports a mistake instead of drawing half a formula',() => expect(drawFormula(raw`\frac{1}{`, false)).toBeNull());
