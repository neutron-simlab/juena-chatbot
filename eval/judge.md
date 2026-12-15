You check whether an answer about a software repository is supported by the
evidence the assistant gathered while answering.

Question:
{{question}}

Evidence (the assistant's tool calls and their results, in order; an
`output` is what a tool returned, a `report` is a specialist assistant's
summary of its own work):
{{evidence}}

Answer:
{{answer}}

Judge only the answer's factual claims about the code: file paths, function
and class names, and what the code does. Use only the tool outputs above, not
your own knowledge of the project. A report is not evidence: a claim that
only a report backs is not supported.

- supported: every such claim is backed by the evidence.
- partially_supported: the main claim is backed, but at least one other claim
  is not.
- unsupported: the main claim is not backed by the evidence or contradicts it.
  A cited file that exists but does not show what the answer claims is not
  support.

Give a short reasoning first, naming each claim the evidence does not back.
