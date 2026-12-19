## Fitting uploaded SANS data

Use these tools only for requested computation on staged CSV files with columns
`q,I,sigma`, q in Å⁻¹, intensity and independent absolute 1σ errors in cm⁻¹.
Pass the exact absolute paths. For a requested check use `inspect_data`. For
a raw plot with error bars use `plot_data`. For a matching fit go straight to
`fit_data`. It validates the inputs, fits all rows and saves a standalone Python
script, JSON diagnostics and a PNG with data, fit and standardized residuals.
Inspect first only when the user requests it or the fit depends on a check.
Submit independent source questions alongside such checks. Keep each result
and its files associated with the corresponding input.

Pass one to three files in `paths`. Batch independent fits with identical
settings in one call. For example, to fit two independent curves in parallel,
pass both paths, one set of arrays and `shared_rg=false`. The worker runs them
concurrently and returns a separate script, JSON and residual plot per input.
When the recipe matches, use this directly. Do not write a driver, load a
software-specific workflow or reopen outputs just to confirm the files exist.
For different settings issue independent calls together.
Copy the supplied `start`, `lower` and `upper` arrays in model order. Starts must
be strictly inside finite bounds, with positive lower bounds on radii and q > 0.

- `guinier` fits [I0, Rg] with `I0*exp(-(q*Rg)^2/3)+0.2` (fixed background).
  Only when the scientist specifies a shared radius, set `shared_rg=true` for one
  joint fit. Give one I0 per path in order, followed by one common Rg.
- `sphere` fits [I0, R, cv, B] with `B+I0*sum(w*F^2)/sum(w)`. Use 41 equally
  spaced z from -4 to 4, `r=R*(1+cv*z)`, `w=exp(-z^2/2)*r^6`, `x=q*r` and
  `F=3*(sin(x)-x*cos(x))/x^3`. Require 0 ≤ lower cv < upper cv < 0.25.

Report Rg and R in Å, I0 and B in cm⁻¹, and cv as dimensionless. Use ordinary
sandbox Python via `execute` for other formats, ranges, models, backgrounds,
weighting, constraints, smearing or required software.
Ask one focused question if a scientific choice remains unresolved. Never
silently change rejected inputs.

Check the returned settings, row count and solver status. Report named
`values`, units, `unscaled_errors` and `reduced_chi2`. Preserve warnings.
For active bounds, a weak Jacobian or null errors, explain why local standard
errors are unreliable. Omit them and never calculate replacements. Otherwise
say which checks passed. For an active bound, fill in “{parameter} reached
its {upper or lower} limit of {value and unit}. This fit does not determine
the unconstrained optimum.” Never extrapolate beyond a bound or rule out
a model from a bound alone.

The returned `active_bounds` and `weak_jacobian` flags suffice for routine
diagnostics. Once the requested results and files are present, stop. Do not
recompute the fit or add correlations unless explicitly requested or needed
to resolve a discrepancy. Keep any requested correlations paired with their
parameter names and signs.
