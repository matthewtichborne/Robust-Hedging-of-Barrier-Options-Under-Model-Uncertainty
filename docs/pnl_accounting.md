# Self-financing P&L accounting

Status: normative Phase 0 specification. The equations below match
`src/robust_hedging/hedging/accounting.py`.

## Timeline and units

Let \(0=t_0<t_1<\dots<t_N=T\). `spot[:, i]` is \(S_i\), and
`target_hedge[:, i]` is the number of underlying units \(h_i\) held over
\([t_i,t_{i+1}]\). The implementation is for a short option: premium \(p_0\) is
received at inception and payoff \(X_T\) is paid at maturity.

The cash account compounds continuously at constant rate \(r\). All amounts are in
currency units per option contract. Positive terminal P&L benefits the option seller;
loss is always the negative of P&L.

## Transaction costs

With previous holding \(h_{i-1}\), where \(h_{-1}=0\), the trade at \(t_i\) is

\[
\Delta h_i = h_i-h_{i-1}.
\]

The one-way proportional cost is

\[
C_i = cS_i|\Delta h_i|,
\]

where \(c\ge0\). This applies to initial establishment, every intermediate
rebalance, and final liquidation. The final trade is \(\Delta h_N=-h_{N-1}\), so

\[
C_N=cS_N|h_{N-1}|.
\]

There is no cost when the target and previous hedge match.

## Recursive self-financing wealth

Set \(B_0^-=p_0\). At each hedge date \(t_i\), \(i=0,\ldots,N-1\), trade at the
observed spot and deduct cost:

\[
B_i^+ = B_i^- - S_i\Delta h_i-C_i.
\]

Accrue that post-trade cash balance to the next date:

\[
B_{i+1}^- = B_i^+e^{r(t_{i+1}-t_i)}.
\]

At maturity, liquidate the remaining stock and pay the option liability:

\[
\Pi_T = B_N^- + S_Nh_{N-1}-C_N-X_T.
\]

Because the liquidation trade is \(-h_{N-1}\), the implementation evaluates the
equivalent cash update `cash -= liquidation_trade * S_T + liquidation_cost`.

## Collapsed reconciliation identity

Define cumulative trading gains

\[
G_T=\sum_{i=0}^{N-1}h_i(S_{i+1}-S_i)
\]

and cash interest

\[
I_T=\sum_{i=0}^{N-1}B_i^+
\left(e^{r(t_{i+1}-t_i)}-1\right).
\]

Then the terminal P&L must satisfy

\[
\boxed{\Pi_T=p_0+G_T+I_T-\sum_{i=0}^{N}C_i-X_T.}
\]

The code evaluates both the recursion and this identity and raises an error if they
differ beyond floating-point tolerance. The reported loss is

\[
L=-\Pi_T,
\]

so larger values are worse.

## Deterministic fixtures

The tests cover:

- zero hedge and zero payoff;
- one buy-and-hold hedge, including liquidation;
- two rebalances with hand-calculated gains;
- initial, intermediate, and terminal costs;
- non-zero cash interest;
- short-option signs and loss orientation;
- long/short symmetry before costs;
- no-hedge positions and zero turnover;
- direct reconciliation of the recursive and collapsed identities.

## Barrier knock-out extension

For a barrier strategy, the target hedge is forced to zero at the first monitored
knock-out date. The existing recursion treats that target change as an ordinary trade,
so the entire previous holding is liquidated at the observed hit-date spot and incurs
the configured proportional cost. All later targets remain zero. If knock-out is first
observed at maturity, the usual terminal liquidation is still charged and the option
payoff is zero.
