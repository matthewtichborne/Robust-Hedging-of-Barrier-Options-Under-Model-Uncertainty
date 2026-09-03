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

## Discrete up-and-out call

For monitoring dates \(t_0,\ldots,t_N\), define

\[
A_i=\prod_{j=0}^{i}\mathbf{1}\{S_{t_j}<H\}.
\]

Equality therefore knocks out, and \(A_i=0\) implies \(A_j=0\) for every later date.
The zero-rebate terminal payoff is

\[
X_T=(S_T-K)^+A_N.
\]

The implemented Phase 2 contract requires \(H>K\), the economically relevant branch
for the initial study.

## Continuous Black--Scholes up-and-out reference

The classical benchmark is continuously monitored and is therefore intentionally
mismatched to the discrete payoff. Let

\[
\mu=\frac{r-q-\sigma^2/2}{\sigma^2},\qquad v=\sigma\sqrt{\tau},
\]

\[
x_1=\frac{\log(S/K)}{v}+(1+\mu)v,\quad
x_2=\frac{\log(S/H)}{v}+(1+\mu)v,
\]

\[
y_1=\frac{\log(H^2/(SK))}{v}+(1+\mu)v,\quad
y_2=\frac{\log(H/S)}{v}+(1+\mu)v.
\]

For \(S<H\) and \(H>K\), the continuous zero-rebate price is

\[
\begin{aligned}
C_{UO}={}&Se^{-q\tau}\left[\Phi(x_1)-\Phi(x_2)
-\left(\frac{H}{S}\right)^{2(\mu+1)}
(\Phi(y_1)-\Phi(y_2))\right]\\
&-Ke^{-r\tau}\left[\Phi(x_1-v)-\Phi(x_2-v)
-\left(\frac{H}{S}\right)^{2\mu}
(\Phi(y_1-v)-\Phi(y_2-v))\right].
\end{aligned}
\]

Price and delta are zero once \(S\ge H\). The implementation differentiates this
formula analytically with respect to spot. Tests compare that delta with a central
finite difference and compare the price with an independent absorbing-density
quadrature.

For the quadrature oracle, log spot is a Brownian motion with drift
\(m=r-q-\sigma^2/2\) killed at \(\log H\). Its transition density is the unrestricted
Gaussian density minus the drift-weighted image density. The discounted payoff is
integrated over \([\log K,\log H]\).

## Heston model

Under the risk-neutral measure,

\[
\frac{dS_t}{S_t}=(r-q)dt+\sqrt{v_t}\,dW_t^S,
\qquad
dv_t=\kappa(\theta-v_t)dt+\xi\sqrt{v_t}\,dW_t^v,
\]

with \(d\langle W^S,W^v\rangle_t=\rho\,dt\). Independent normals
\(Z_v,Z_\perp\) produce \(Z_S=\rho Z_v+\sqrt{1-\rho^2}Z_\perp\).

### Projected full-truncation Euler reference

With \(v_i^+=\max(v_i,0)\),

\[
\tilde v_{i+1}=v_i+\kappa(\theta-v_i^+)\Delta t
+\xi\sqrt{v_i^+\Delta t}\,Z_v,
\qquad v_{i+1}=\max(\tilde v_{i+1},0),
\]

\[
\log(S_{i+1}/S_i)=(r-q-v_i^+/2)\Delta t
+\sqrt{v_i^+\Delta t}\,Z_S.
\]

The final projection keeps stored variance non-negative but introduces documented
discretisation bias. This scheme is a debugging reference, not the production engine.

### Andersen quadratic-exponential variance

Let \(m\) and \(s^2\) be the exact conditional CIR mean and variance and
\(\psi=s^2/m^2\). For \(\psi\le1.5\), QE samples

\[
v_{i+1}=a(\sqrt{b^2}+Z_v)^2,
\]

with \(a\) and \(b^2\) chosen to match \(m,s^2\). Above the threshold it uses a mass
\(p=(\psi-1)/(\psi+1)\) at zero and an exponential tail with
\(\beta=(1-p)/m\).

Spot uses the standard QE coefficients \(K_1,\ldots,K_4\):

\[
\Delta\log S=(r-q)\Delta t+K_0+K_1v_i+K_2v_{i+1}
+\sqrt{K_3v_i+K_4v_{i+1}}Z_\perp.
\]

Rather than using a fixed approximate \(K_0\), the implementation calculates the
conditional moment-generating function of the active QE branch at
\(A=K_2+K_4/2\) and sets

\[
K_0=-(K_1+K_3/2)v_i-\log\mathbb{E}_i[e^{Av_{i+1}}].
\]

This makes the conditional expected gross spot return exactly
\(e^{(r-q)\Delta t}\) whenever the required moment exists.

### Deterministic variance limit

When \(\xi=0\),

\[
v_{t+\Delta t}=\theta+(v_t-\theta)e^{-\kappa\Delta t},
\]

\[
\int_t^{t+\Delta t}v_sds=\theta\Delta t
+(v_t-\theta)\frac{1-e^{-\kappa\Delta t}}{\kappa}.
\]

Both schemes use these exact expressions. Correlation is irrelevant because the
variance Brownian shock disappears.

### Semi-analytic European price

The independent reference evaluates the standard Heston characteristic function and

\[
C_0=S_0e^{-qT}P_1-Ke^{-rT}P_2,
\]

where each probability is a one-dimensional Fourier integral. The complex square-root
branch is chosen with non-negative real part and integration is truncated only after
cutoff-stability validation. When \(\xi=0\), the implementation reduces directly to
Black--Scholes using exact average integrated variance.

## Bates jump-stochastic-volatility model

The disclosed Phase 4 generator augments Heston with an independent compound-Poisson
jump process:

\[
\frac{dS_t}{S_{t-}}=(r-q-\lambda\kappa_J)dt+\sqrt{v_t}\,dW_t^S
+(J-1)dN_t,
\qquad \log J\sim N(\mu_J,\sigma_J^2),
\]

where \(\kappa_J=\mathbb E[J-1]=e^{\mu_J+\sigma_J^2/2}-1\). For each interval the
implementation draws \(N_i\sim\operatorname{Poisson}(\lambda\Delta t)\) and aggregates
all log jumps exactly as

\[
L_i=N_i\mu_J+\sqrt{N_i}\sigma_J Z_i.
\]

It adds \(L_i-\lambda\kappa_J\Delta t\) to the QE-M log-spot transition. This preserves
the risk-neutral spot drift while retaining the Phase 3 stochastic-variance engine.
The independent vanilla reference multiplies the Heston characteristic function by
the compensated compound-Poisson characteristic exponent.

## Two-state regime-switching volatility model

A hidden Markov state \(R_i\in\{0,1\}\) selects
\((v_0,\kappa,\theta,\xi,\rho)_{R_i}\) over interval \([t_i,t_{i+1}]\). The chain moves
at the interval end with the disclosed per-step transition matrix \(P\). Conditional on
the current state, variance uses projected full-truncation Euler and spot uses

\[
\Delta\log S_i=(r-q)\Delta t-\tfrac12v_i^+\Delta t
+\sqrt{v_i^+\Delta t}\left(\rho_{R_i}Z_{v,i}
+\sqrt{1-\rho_{R_i}^2}Z_{\perp,i}\right).
\]

For \(\xi_{R_i}=0\), exact deterministic mean reversion and integrated variance replace
the Euler transition. The regime path is diagnostic/evaluation metadata and is not an
observable hedge input.

## Local minimum-variance hedge

Let \(\phi_i\) contain an intercept, scaled current variance, and the frozen
Black--Scholes barrier delta. On independent training paths, each date fits

\[
e^{-rT}X_T/S_0 \approx a_i^\top\phi_i
+ b_i^\top\phi_i\,\frac{\widetilde S_{i+1}-\widetilde S_i}{S_0},
\qquad \widetilde S_i=e^{-rt_i}S_i,
\]

by ridge regression. The hedge over the next interval is
\(h_i=b_i^\top\phi_i\), clipped to the common position bounds and set to zero when
the option is no longer alive. Separate date coefficients supply time dependence.
The label may use the realised terminal training liability, but evaluation features use
only information available at the current date; fit, ridge-selection, stability, and
evaluation paths have disjoint seeds.

## Nominal neural hedge

At each date a shared feed-forward policy receives only current normalised state and
the previous hedge. Its target is bounded as

\[
h_i=h_{\max}\tanh(f_\omega(x_i)),
\]

then multiplied by the alive indicator. On zero-rate paths the centred seller loss is

\[
L=X_T-\mathbb E_{\mathrm{batch}}[X_T]
-\sum_i h_i(S_{i+1}-S_i)
+c\sum_{i=0}^{N}S_i|h_i-h_{i-1}|,
\]

with \(h_{-1}=h_N=0\), so establishment, rebalancing, and liquidation are included.
The training objective is the Rockafellar--Uryasev form

\[
\eta+\frac{1}{1-\alpha}\mathbb E[(L-\eta)^+],\qquad \alpha=0.95,
\]

with `eta` trained jointly. Full-batch reporting evaluates the exact empirical minimum
at the empirical quantile.

## Parameter-robust neural objective

For Heston training environments \(e=1,\ldots,m\), let \(R_e(\omega)\) be the
environment-specific empirical 95% CVaR. Phase 7 uses

\[
R_{\mathrm{robust}}(\omega)=\frac{1}{\beta}
\log\left(\frac1m\sum_{e=1}^m e^{\beta R_e(\omega)}\right).
\]

The division by \(m\) makes the aggregate equal to the common risk when all group
risks coincide. Heston parameters are sampled once per environment from frozen bounded
uniform distributions; Bates and regime paths are not training inputs.
