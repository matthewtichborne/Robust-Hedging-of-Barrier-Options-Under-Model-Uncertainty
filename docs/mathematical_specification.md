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
Phase 1.

## Black--Scholes Greeks

For positive volatility and time to maturity \(\tau\), the implementation uses

\[
\Delta=e^{-q\tau}\Phi(d_1),\qquad
\Gamma=\frac{e^{-q\tau}\phi(d_1)}{S\sigma\sqrt{\tau}},
\]

\[
\mathcal{V}=Se^{-q\tau}\phi(d_1)\sqrt{\tau},\qquad
\rho_r=K\tau e^{-r\tau}\Phi(d_2),
\]

and conventional calendar-time theta

\[
\Theta=-\frac{Se^{-q\tau}\phi(d_1)\sigma}{2\sqrt{\tau}}
+qSe^{-q\tau}\Phi(d_1)-rKe^{-r\tau}\Phi(d_2).
\]

Vega and rho are reported per unit change in volatility and continuously compounded
rate, not per percentage point. Analytic Greeks are checked against reference values
and central finite differences.

## Monte Carlo estimator

For terminal payoff samples \(X_T^{(j)}\), the price estimator is

\[
\widehat C_0=\frac{1}{n}\sum_{j=1}^n e^{-rT}X_T^{(j)}.
\]

Its reported standard error is the sample standard deviation of discounted payoffs
divided by \(\sqrt n\). The two-sided interval uses the standard-normal quantile at the
configured confidence level. This is an asymptotic Monte Carlo interval, not an exact
finite-sample guarantee.

## Vanilla delta hedge

At every rebalance date before expiry, the strategy holds the analytic call delta

\[
h_i=e^{-q(T-t_i)}\Phi(d_1(S_i,T-t_i)).
\]

The analytic Black--Scholes call price is the initial premium. The positions are passed
unchanged into the Phase 0 self-financing ledger, including initial trade and terminal
liquidation. The validated experiment uses `q = 0` because dividend cash flows are not
part of the Phase 0 ledger.
