# Phase 0 mathematical specification

## Risk-neutral GBM

Under the risk-neutral measure,

\[
\frac{dS_t}{S_t} = (r-q)\,dt + \sigma\,dW_t.
\]

For a time interval \(\Delta t\), the implementation uses the exact transition

\[
S_{t+\Delta t} = S_t\exp\left[
  \left(r-q-\tfrac12\sigma^2\right)\Delta t
  + \sigma\sqrt{\Delta t}\,Z
\right],\qquad Z\sim N(0,1).
\]

There is no Euler discretisation error. Seeded pseudorandom standard normals are the
default; callers may inject an array of standard normals for deterministic fixtures or
future common-random-number comparisons.

At maturity \(T\),

\[
\mathbb{E}[S_T] = S_0e^{(r-q)T},
\]

\[
\operatorname{Var}(S_T) = S_0^2e^{2(r-q)T}
\left(e^{\sigma^2T}-1\right).
\]

These identities are checked in the seeded numerical experiment.

## European call control

The payoff is

\[
X_T = \max(S_T-K,0).
\]

The Phase 0 scalar oracle implements the Black--Scholes price

\[
C_0 = S_0e^{-qT}\Phi(d_1)-Ke^{-rT}\Phi(d_2),
\]

\[
d_1 = \frac{\log(S_0/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt{T}},
\qquad d_2=d_1-\sigma\sqrt{T}.
\]

For \(\sigma=0\), it returns
\(\max(S_0e^{-qT}-Ke^{-rT},0)\). Greeks and dynamic delta hedging belong to
Phase 1 and are intentionally absent.
