# Cell formulas — paste into row 2 and drag down

`setupSpreadsheet()` creates the tabs and headers. These formulas go in the body rows.
All named functions must be registered first via **Data → Named functions**.

---

## PerGame_Edge (cols A–S, row 2)

> Assumes row N of PerGame_Edge maps to row N of Odds (simplest approach).
> For a filtered view, replace A2:F2 with the QUERY alternative shown at the bottom.

```
A2  =IFERROR(INDEX(Odds!C:C, ROW()), "")
B2  =IFERROR(VLOOKUP(A2, PlayerStats!A:C, 2, FALSE), "")
C2  =IFERROR(VLOOKUP(A2, PlayerStats!A:C, 3, FALSE), "")
D2  =IFERROR(INDEX(Odds!F:F, ROW()), "")
E2  =IFERROR(INDEX(Odds!G:G, ROW()), "")
F2  =IFERROR(INDEX(Odds!H:H, ROW()), "")
G2  =IFERROR(AMERICAN_TO_PROB(E2), "")
H2  =IFERROR(AMERICAN_TO_PROB(F2), "")
I2  =IFERROR(DEVIG_OVER(G2, H2), "")
J2  =IFERROR(DEVIG_UNDER(G2, H2), "")
K2  =IFERROR(
       VLOOKUP(A2, PlayerStats!A:L, 11, FALSE)
       * Config!B10
       * Config!B11
       * IFS(
           VLOOKUP(A2, Watchlist!A:E, 5, FALSE)<=4, Config!B7,
           VLOOKUP(A2, Watchlist!A:E, 5, FALSE)<=6, Config!B8,
           TRUE, Config!B9
         ),
       "")
L2  =IFERROR(POISSON_OVER(K2, D2), "")
M2  =IFERROR(1-L2, "")
N2  =IFERROR(L2-I2, "")
O2  =IFERROR(M2-J2, "")
P2  =IFERROR(EV_PER_100(E2, L2), "")
Q2  =IFERROR(EV_PER_100(F2, M2), "")
R2  =IFERROR(KELLY_FRAC(L2, E2, Config!B5), "")
S2  =IFERROR(KELLY_FRAC(M2, F2, Config!B5), "")
```

**Alternative A2 (filter to scope='game' only):**
```
A2  =QUERY(Odds!A:I, "SELECT C, F, G, H WHERE B = 'game' AND C IS NOT NULL", 0)
```
Then layer VLOOKUPs and named functions starting at column E.

---

## Season_Edge (cols A–U, row 2)

Columns A–I: same pattern as PerGame_Edge but sourcing scope='season' rows from Odds.

```
A2  =IFERROR(INDEX(Odds!C:C, ROW()), "")
B2  =IFERROR(VLOOKUP(A2, PlayerStats!A:C, 2, FALSE), "")
C2  =IFERROR(INDEX(Odds!F:F, ROW()), "")
D2  =IFERROR(INDEX(Odds!G:G, ROW()), "")
E2  =IFERROR(INDEX(Odds!H:H, ROW()), "")
F2  =IFERROR(AMERICAN_TO_PROB(D2), "")
G2  =IFERROR(AMERICAN_TO_PROB(E2), "")
H2  =IFERROR(DEVIG_OVER(F2, G2), "")
I2  =IFERROR(DEVIG_UNDER(F2, G2), "")
J2  =IFERROR(VLOOKUP(A2, PlayerStats!A:I, 9, FALSE), "")
K2  =IFERROR(VLOOKUP(A2, PlayerStats!A:D, 4, FALSE), "")
L2  =IFERROR(VLOOKUP(A2, PlayerStats!A:M, 13, FALSE), "")
M2  =IFERROR(VLOOKUP(A2, PlayerStats!A:J, 10, FALSE), "")
N2  =IFERROR(VLOOKUP(A2, PlayerStats!A:I, 9, FALSE) + M2 * VLOOKUP(A2, PlayerStats!A:M, 13, FALSE), "")
O2  =IFERROR(SQRT(M2 * VLOOKUP(A2, PlayerStats!A:M, 13, FALSE) * Config!B12), "")
P2  =IFERROR(NORMAL_OVER(N2, O2, C2), "")
Q2  =IFERROR(1-P2, "")
R2  =IFERROR(P2-H2, "")
S2  =IFERROR(Q2-I2, "")
T2  =IFERROR(EV_PER_100(D2, P2), "")
U2  =IFERROR(EV_PER_100(E2, Q2), "")
```

---

## Conditional formatting

Apply to **PerGame_Edge!N2:O500** and **Season_Edge!R2:S500**:

| Condition            | Fill  |
|----------------------|-------|
| value >= Config!$B$4 | Green |
| value >= 0.01        | Amber |
| value < -0.01        | Red   |

Use **Format → Conditional formatting → Custom formula** with absolute reference to Config:
- `=N2>=Config!$B$4`  → green
- `=AND(N2>=0.01, N2<Config!$B$4)` → amber
- `=N2<-0.01` → red

---

## Config tab reference (B column offsets)

| Row | Key              | Value         |
|-----|------------------|---------------|
| B2  | season           | 2026          |
| B3  | date             | =TEXT(TODAY(),"yyyy-mm-dd") |
| B4  | edgeThreshold    | 0.03          |
| B5  | kellyCap         | 0.25          |
| B6  | last30Days       | 30            |
| B7  | lineupBoostTop4  | 1.05          |
| B8  | lineupBoostMid   | 1.00          |
| B9  | lineupBoostBottom| 0.92          |
| B10 | parkFactorDefault| 1.00          |
| B11 | starterAdjDefault| 1.00          |
| B12 | overdispersion   | 1.30          |
