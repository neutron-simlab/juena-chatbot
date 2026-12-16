The curve follows from three steps: the scattering length density of each layer, the amplitude of one particle, and an average over all sizes.

### 1. Momentum transfer and contrast

For neutrons of wavelength \(\lambda\) scattered by the angle \(2\theta\), the momentum transfer is

\[
q = |\mathbf{k}_f - \mathbf{k}_i| = \frac{4\pi}{\lambda}\,\sin\theta \tag{1}
\]

A small-angle instrument covers about $0.003 < q < 0.5\ \text{Å}^{-1}$.

The scattering length density of a layer is $\rho = \sum_j b_j / V_m$. With $\rho_{\ce{H2O}} = -0.56 \times 10^{-6}\,\angstrom^{-2}$ and $\rho_{\ce{D2O}} = 6.36 \times 10^{-6}\,\angstrom^{-2}$, a mixture with the volume fraction $\varphi$ of \ce{D2O} has

$$\rho_s(\varphi) = \varphi\,\rho_{\ce{D2O}} + (1-\varphi)\,\rho_{\ce{H2O}} \tag{2}$$

A silica core with $\rho_c = 3.47 \times 10^{-6}\,\angstrom^{-2}$ therefore becomes invisible at $\varphi = (\rho_c - \rho_{\ce{H2O}})/(\rho_{\ce{D2O}} - \rho_{\ce{H2O}}) \approx 0.58$.

### 2. Amplitude of one particle

For a homogeneous sphere the integral over the volume can be solved exactly:

$$
\begin{aligned}
F(q) &= \int_V \Delta\rho\; e^{i\mathbf{q}\cdot\mathbf{r}}\,\mathrm{d}^3r
      = 4\pi\,\Delta\rho \int_0^{R} r^2\,\frac{\sin qr}{qr}\,\mathrm{d}r \\
     &= 4\pi\,\Delta\rho\;\frac{\sin qR - qR\cos qR}{q^3} \\
     &= V\,\Delta\rho\; f(qR), \qquad f(x) = \frac{3\,(\sin x - x\cos x)}{x^3}
\end{aligned} \tag{3}
$$

A core of radius $R_c$ inside a shell that ends at $R_s$ is the sum of two such spheres:

$$
F_{\text{cs}}(q) = (\rho_c - \rho_{\text{sh}})\,V_c\,f(qR_c) + (\rho_{\text{sh}} - \rho_s)\,V_s\,f(qR_s) \tag{4}
$$

### 3. Average over all sizes

With $n_p$ particles per volume, the size distribution $D(R)$ and a flat background $B$, the measured intensity is

$$
I(q) = n_p\,S(q) \int_0^\infty \underbrace{\frac{1}{\sqrt{2\pi}\,\sigma R}\,\exp\!\left[-\frac{\ln^2(R/R_0)}{2\sigma^2}\right]}_{D(R)}\; \Big| (\rho_c - \rho_{\text{sh}})\,V_c\,f(qR_c) + (\rho_{\text{sh}} - \rho_s)\,V_s\,f(qR_s) \Big|^2 \mathrm{d}R + B \tag{5}
$$

### 4. Checks that need no model

| Region | Law | What it gives |
| --- | --- | --- |
| Small $q$, $qR_g \lesssim 1.3$ | $I(q) \approx I(0)\,e^{-q^2R_g^2/3}$ | $R_g$, and $R = \sqrt{5/3}\,R_g$ for a sphere |
| Large $q$ | $I(q) \approx 2\pi\,(\Delta\rho)^2\,\frac{S}{V}\,q^{-4}$ | Surface per volume $S/V$ |
| All $q$ | $\int_0^\infty q^2 I(q)\,\mathrm{d}q = 2\pi^2\phi(1-\phi)(\Delta\rho)^2$ | Volume fraction $\phi$ |

---

### 5. Fitting

1. Minimise the weighted sum of squares over the parameters $\mathbf{p} = (R_0, \sigma, n_p, B)$:
   \[
   \chi^2(\mathbf{p}) = \sum_{k=1}^{N} \left[\frac{I_k - I(q_k;\mathbf{p})}{\sigma_k}\right]^2
   \]
2. Take the uncertainties from the diagonal of the covariance matrix, with the Jacobian $J$:
   \[
   C = \left(J^{\mathsf{T}} W J\right)^{-1}, \qquad
   W = \begin{pmatrix} \sigma_1^{-2} & & \\ & \ddots & \\ & & \sigma_N^{-2} \end{pmatrix}
   \]

In practice, $R_0$ and $\sigma$ are fixed by the minima of $f(x)$, the first of which lies at $x \approx 4.49$, while $n_p$ only scales the curve.

```python
import jscatter as js

data = js.dA("/workspace/uploads/silica_sans.dat")
```
