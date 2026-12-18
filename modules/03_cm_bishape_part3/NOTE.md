# Module 03 -- CM Bi-Shape Part 3

## Notation convention

We write `log_2` for the base-two logarithm and `ln` for the natural
logarithm. Code identifiers use `log2` and `ln` respectively. The paper
uses an unsubscripted logarithm for base two.

### Ring conventions

One set of conventions is used throughout this note and the script beside it.
`K` is a power-of-two cyclotomic field: `K = Q(zeta_2n)` with `n = 2^r` and
`r` at least 1, so `n = [K : Q]` is the CM degree and `n` is at least 2. Its
ring of integers is `R = Z[zeta_2n]`, which is `Z[x] / (x^n + 1)` with `Z`-basis
`1, x, ..., x^(n-1)`, because `x^n + 1` is the `2n`-th cyclotomic polynomial for
`n` a power of two. Complex conjugation is the CM involution `x -> x^(-1)`, and
since `x^n = -1` that is `x -> -x^(n-1)`, so it needs no division. The totally
real subfield is `E_N` of degree `N = n / 2`, with ring of integers
`O_N = Z[theta_1]` for `theta_1 = x + x^(-1)`; `N` is an integer because `n` is
even, and `N` is at least 1. At the smallest case `n = 2`: `K = Q(i)`,
`R = Z[i]`, `N = 1`, `E_1 = Q` and `O_1 = Z`. The distinguished unit is

```
j_im := zeta_2n^(n/2) = x^(n/2),   with   j_im^2 = -1   and   conj(j_im) = -j_im
```

which is in `R` because `n / 2` is an integer, and is a unit because it is a
power of a root of unity. At `n = 2` it is `i`. The `N` CM places are
`w_l(zeta_2n) = exp(i pi (2 l + 1) / n)` for `l = 0, ..., N - 1`. Shapes and
partitions are written `alpha`, `beta`; `|alpha|` is the size; `c_r(alpha)` is
the height of the `r`-th column, that is the `r`-th part of the conjugate
partition.

## What this module is

This module presents three positive results and one obstruction for the
CM bi-shape route. The standalone verifier compares its results with the
committed `stdout.json` and prints a one-line confirmation on success.
The JSON report contains the comparisons discussed below.

Anchor: `01-quasi-polynomial-quantum-algorithms.pdf`, 283 pp., at commit
`6bb031d7ecd6f25331359cd20e5d4333f389da9b`, SHA-256
`7b71950d47bea41760b3e32908c7f90f470074d2d8e289c5daec01c139559b22`. The
Definition 16.5 (Shape bound) and Lemma 16.7 (a sum over the positive-root sets)
are cited for section 1 only, where they tie the column cutoff to the exponents
counted there. Section 4's closure proof cites, from the same anchored
manuscript, the width-reduction identity (17.4), the
admissible-family definition 17.11, the exact exponent identity of Lemma 16.8,
the Weyl-lattice statement of Lemma 20.10, the irreducibility hypotheses of
Lemma 17.2(a) and Lemma 21.8, the symmetric-lift form of Lemma 21.9(b), the
polynomial-time projection of Lemma C.3(a), and the bit-length statement of
Lemma D.3. Nothing outside this tree and that anchored manuscript is cited
anywhere in this module.

## Section 1 -- the exponent ladder

Counts the positive roots and the Grassmannian dimension along both routes: the
restricted-scalars route over the real subfield, and the bi-shape route.

The bi-shape route carries `r(r - 1)` positive roots against `r(2 r - 1)` for the
restricted-scalars route, a ratio of `(2 r - 1)/(r - 1)`. At the ranks of
interest that is 9/4 at `r = 5`, 13/6 at `r = 7`, 17/8 at `r = 9`. Since the
leading cost term goes as the square of the exponent at a fixed column cutoff,
those correspond to factors of roughly 5.06, 4.69 and 4.52.

**Read this with the caveat attached.** It is the exponent only. Whether the
bi-shape route is available at a given target depends on hypotheses on the module
that this section does not address, and the column cutoff `D` also moves between
the two routes. A smaller exponent here is not on its own a cost improvement, and
the module does not claim one.

## Section 2 -- freeness and determinant certificates

The CM route needs two hypotheses on the lattice: that it is free as a module
over the ring, and that its determinant is a positive rational with the same
absolute value at every place. Section 2 discharges both at every primal target
in this release by exhibiting a basis, rather than assuming them.

For the primal Module-LWE lattice the matrix `[[I, 0], [-A, q I]]` is a basis,
and this holds for **every** `A`, rank and modulus, not only the sets tested: a
lattice point has `y` congruent to `-A x` modulo `q`, so `y = -A x + q z`
determines `z` uniquely, which is exactly multiplication by that matrix. The
three certificates below are spot checks of a general fact rather than three
isolated results. It is still only a statement about one lattice and its basis:
it does not show that a complete induction runs on a transformed input.
The certificate matches its absolute determinant in the coefficient embedding
against the index `q^(m n)` that surjectivity of the congruence map forces;
containment plus equal index gives equality. So the lattice is free of rank
`d + m` and its determinant is `q^m`. The report contains three certificates, at
`(n, q, d, m)` of `(4, 17, 1, 1)`, `(4, 17, 2, 2)` and `(8, 13, 2, 2)`, with the
determinants computed fraction-free over the integers.

**Scope limit.** Section 2 exhibits the explicit unweighted free basis `B`
(`det(B) = q^m`) for primal Module-LWE lattices, and for any free primal basis
`B` and nonzero rational weight `w` the Kannan block extension splits freely
with signed determinant `det(B) w` and Hermitian Gram determinant `|det(B) w|^2`
(giving `q^m w` -- positive rational `q^m w > 0` for `w > 0`, magnitude
`|q^m w|` -- and Hermitian Gram determinant `q^(2m) w^2` on the unweighted
Module-LWE graph extensions used with `w > 0` in `Module 05` and `Module 06`
Section 1). Coordinate-weighted `Module-SIS` lattices, general dualised modules,
and non-free ambient projective modules are not certified in this module: their
Steinitz class and place-independent rational determinant must be established
separately (for instance, [M06/NOTE.md](../06_mldsa_and_msis/NOTE.md)
`Theorem M06.5(a)` supplies explicit free bases and positive rational
place-independent determinant certificates for its coordinate-weighted
`Module-SIS` primal module and trace dual). The proof here excludes a non-free ambient projective module.
It covers non-free *submodules* because the norm identity on a
conjugate-stable ideal descends to the real subfield.

## Section 3 -- the off-diagonal obstruction

This is the negative half of the module, and it closes off one route rather than
the result.

For a Weyl module `L` of complex dimension `D`, the conjugate-invariant bi-shape
space is the space of Hermitian forms on `L`, of real dimension `D^2`. The second
stage of the induction needs to control its second symmetric power, of real
dimension `D^2 (D^2 + 1) / 2`. The diagonal bi-shapes available to it are indexed
by the irreducible constituents of `L` tensor `L`, each contributing the square of
its dimension.

The criterion is general, and rests on one identity. Since
`dim Sym^2 L = D(D + 1)/2` and `dim Lambda^2 L = D(D - 1)/2`,

```
D^2 (D^2 + 1) / 2  =  (dim Sym^2 L)^2  +  (dim Lambda^2 L)^2
```

identically, for every `D`. That identity is not algebraic luck. Under the
signed interchange of the two tensor factors, the complexified second symmetric
power of the bi-shape space has exactly two blocks, `End(Sym^2 L)` and
`End(Lambda^2 L)`, up to dual conventions, and their dimensions are the two
squares. A diagonal construction decomposes each square into irreducibles and
keeps the endomorphisms of each individual summand, so what it drops is
precisely the cross maps `Hom(L_alpha, L_beta)` between distinct summands. The
deficit below is exactly the dimension of those cross maps, which is why it
vanishes when there is nothing to cross.

Counting it: the diagonal bi-shapes are indexed by the *irreducible*
constituents of `L` tensor `L`, and every one of those lies in `Sym^2 L` or in
`Lambda^2 L`, so the irreducible decomposition refines the two-term one. Refining strictly lowers a sum of squares: splitting a summand of
dimension `a + b` replaces `(a + b)^2` by `a^2 + b^2`. Hence the diagonal total
never exceeds the target, and equals it exactly when nothing splits. That gives:

> diagonal bi-shapes cover the target at one squaring **if and only if** every
> nonzero square among `Sym^2 L` and `Lambda^2 L` is irreducible.

The qualifier "nonzero" matters at `D = 1`, where `Lambda^2 L` is the zero
module and so imposes no condition rather than failing one.

Both irreducibility questions reduce to comparing two dimensions, because the
leading constituent of each square occurs with multiplicity one: for `Sym^2 L`
it is the Cartan square `L_(2 lambda)`, and for `Lambda^2 L` it is
`L_(lambda + mu)` where `mu` is a weight one simple root below `lambda`.

When `lambda` has several positive Dynkin labels there are several such weights
and no unique "second-highest" one, and different choices name **different**
constituents. At `lambda = (2, 1, 0)` in rank three the two lowerings give
highest weights `(3, 3, 0)` and `(4, 1, 1)`, which are distinct even though both
have dimension 10. The test is unaffected, because it needs only that the
constituent it names be a proper one: any proper constituent of `Lambda^2 L`
witnesses that `Lambda^2 L` is reducible, and at that weight `Lambda^2 L` has
dimension 28, so either choice witnesses it. The lowerings do not name the same
constituent under two names, and an argument that assumed they did would be
wrong.

So two evaluations of the Weyl dimension formula settle the question, with no
plethysm and no Littlewood-Richardson coefficients.

**All three ranks used in this release are obstructed**, established on this
criterion: ranks 5, 7 and 9 at the weight `(2, 2)`, where `D` is 50, 196 and
540. In each case both squares are reducible.

A naming caution: `(2, 2)` is a 2-by-2 rectangle, which is not the same thing as
"two columns" in general, and the obstruction pertains to this weight. This
module does not establish where an induction is forced to handle this particular
shape; that question belongs to the sections that drive the induction.

### The shortfall at those weights, exactly

The size of the shortfall, and not only its positivity, is established exactly
at these targets.

At the weight `(2, 2)`, Jacobi-Trudi via `s_(2,2) = h_2^2 - h_3 h_1`, with Pieri
applied twice to each product, gives six constituents of `L` tensor `L`, each
with multiplicity one, of shapes `(4,4)`, `(4,3,1)`, `(4,2,2)`, `(3,3,1,1)`,
`(3,2,2,1)` and `(2,2,2,2)`. The diagonal total is the sum of their squared
dimensions:

| rank | `D` | target | diagonal total | exact shortfall |
| --- | --- | --- | --- | --- |
| 5 | 50 | 3126250 | 1731150 | **1395100** |
| 7 | 196 | 737913736 | 363703480 | **374210256** |
| 9 | 540 | 42515425800 | 19784704248 | **22730721552** |

These are exact integers at the weights this release actually uses, so nothing
is borrowed from the rank-two family and no parity assignment is needed. The
computation carries its own check: the six constituent dimensions must sum to
`D^2`, since they decompose `L` tensor `L`, and the script raises rather than
reporting a flag if they do not. At rank 5 they are
`490, 1050, 560, 210, 175, 15`, summing to 2500.

### Scope: this is one squaring step, not the induction

The criterion speaks about a single squaring. It does **not** say that any
induction closes or fails to close overall, and a positive verdict does not
propagate, because the next step squares a different module. The report includes a
worked example: the rank-two standard module (`D = 2`) is covered at one
squaring, and `Sym^2` of it (`D = 3`), which is exactly what the next step
squares, is not. Reading this section as a statement about the induction as a
whole would be wrong in both directions.

### Where the closure is proved

The closure that this obstruction forces any route to pay for is proved in
section 4 below, within the scope stated there. Section 3's contribution is the
reason that work is needed: it rules out the cheaper diagonal-only argument, so
any induction passing through these steps must carry the off-diagonal
same-parity sesquilinear pairs. The obstruction is the justification for the
off-diagonal construction, not a barrier to it.

### The obstruction is not a function of `D`

This is worth stating plainly, because the natural shortcut is wrong. Two
modules of the same dimension can get opposite verdicts, and the report includes a
pair as negative controls: `Sym^4` of the rank-two standard module and the
rank-five standard module both have `D = 5`, and the first is obstructed while
the second closes. So no correct argument reads the obstruction off the
dimension.

### The rank-two family, where the shortfall has a closed form

Inside the family `L = Sym^m(X)`, with `D = m + 1`, Clebsch-Gordan gives the
constituents, the diagonal total is `D (4 D^2 - 1) / 3`, and the shortfall
factors:

```
D^2 (D^2 + 1) / 2  -  D (4 D^2 - 1) / 3  =  D (D - 1) (D - 2) (3 D + 1) / 6
```

verified two ways for `D` up to 39, and vanishing exactly for `D` at most 2. On
this family the closed form and the general criterion are independent routes to
the same verdict, and the module checks that they agree at every member. The
closed form is specific to the family and does **not** transfer to other
weights; the criterion is what settles those, and the table above gives the
exact shortfall at the weights this release uses.

**One trap in reading the JSON, flagged because it is easy to fall into.** The
rank-two gap table happens to contain a `D = 50` row, for `Sym^49` of a
rank-two module, and the rank-five target at two columns also has `D = 50`.
Those are two genuinely different modules that share a dimension, and
subtracting across them gives a wrong shortfall. The rank-two diagonal total
applies only to the rank-two module. The JSON carries an explicit flag to that
effect, and the table's key names the family.

## Section 4 -- the off-diagonal CM Hermitian closure

Everything in this section is proved here and checked by the script beside this
file, in exact integer, exact rational or interval arithmetic. Two inputs are
cited rather than re-derived, and both are named where they are used. The ring
conventions are the ones fixed at the top of this note and are used without
restatement.

### 4.1 A division-free integral complexification

**Theorem M03.1.** Let `n = 2^r` be at least 2, `R = Z[zeta_2n]`, `O_N` its
totally real subring, and `j_im = x^(n/2)`. Then `j_im^2 = -1` and
`conj(j_im) = -j_im`, and for every `O_N`-linear functional `xi` on the
Hermitian space, writing `F(z, w) = xi(w tensor conj z)` and
`b(z, w) = xi(z tensor conj w + w tensor conj z)`,

```
Phi(z, w) := b(z, w) - j_im * b(z, j_im * w) = 2 * F(z, w)   in R
```

integrally and with no division, and the unnormalized relative trace satisfies
`Tr_{K/E_N}(Phi) = 2 b = Tr_{K/E_N}(b)`.

*Proof.* `F` is `K`-linear in `w` and conjugate-linear in `z`, so
`b = F + conj(F)`, which is fixed by conjugation and therefore lies in `O_N`.
Linearity in `w` gives, using `conj(j_im) = -j_im`,

```
b(z, j_im w) = j_im F + conj(j_im F) = j_im F - j_im conj(F)
             = j_im (F - conj(F)).
```

Multiplying by `j_im` and using `j_im^2 = -1`,

```
j_im * b(z, j_im * w) = -(F - conj(F)) = conj(F) - F,
```

so `Phi = (F + conj(F)) - (conj(F) - F) = 2 F`. Every term is an element of `R`
and no step divides. For the trace, `Tr(y) = y + conj(y)`, so

```
Tr(Phi) = 2F + conj(2F) = 2(F + conj(F)) = 2b,   Tr(b) = b + conj(b) = 2b
```

the second because `b` is already real; the imaginary term contributes trace
zero. QED

Two remarks the script also checks. In the opposite sesquilinear convention
`G(z, w) = xi(z tensor conj w) = conj(F)` the sign flips and
`b + j_im b(z, j_im w) = 2 G`. And `j_im^2 = -1` is what carries the argument,
not mere invertibility: substituting another unit of `R`, for instance
`x^(n/2 + 1)`, breaks the identity, and the script exhibits that as a negative
control. There is no need for the quotient `2 / (2 - theta_2)` that a four-term
lift would introduce, so no denominator ever appears.

At the smallest case `n = 2` this reads `R = Z[i]`, `N = 1`, `j_im = i`, and the
identity is the familiar `b(z, w) - i b(z, i w) = 2 F(z, w)`. The script runs
the identities at `n = 2, 4, 8, 16, 32`.

### 4.2 The two-copy Cartan split and the stage margin

**Theorem M03.2.** With `A(W) = W + conj(W)` and
`B(W) = -j_im (W - conj(W))`, where `conj` is the conjugate transpose,

```
A(W) + j_im * B(W) = 2 W,
```

and `A(W)` and `B(W)` are both Hermitian over `O_N`. At every CM place
`w_l(j_im) = (-1)^l i`, and because `j_im` enters the split twice the product
the margin sees is `w_l(j_im) * (-w_l(j_im)) = +1` at every place at once.
Consequently the complexified pair carries the factors 8 and 4, and

```
Tr_C( (8 G^Herm)^(-1) (4 phi^C) ) = (1/2) Tr_R( G^(-1) phi ) <= 1/2.
```

*Proof.* `A + j_im B = (W + conj W) - j_im^2 (W - conj W) = 2 W` since
`j_im^2 = -1`. Applying the conjugate transpose, `conj(A) = conj W + W = A`,
and `conj(B) = -conj(j_im)(conj W - W) = j_im (conj W - W) = B`, so both parts
are Hermitian. For the places, `w_l(zeta_2n) = exp(i pi (2 l + 1) / n)` gives
`w_l(j_im) = exp(i pi (2 l + 1) / 2) = (-1)^l i`, so
`-w_l(j_im)^2 = 1` at each `l`; this is forced in advance by `j_im^2 = -1`,
which holds in `R` before any embedding, so no place-by-place case analysis is
needed. The Hermitian complexification of a real pair has the same matrix
entries, and the complex trace of a real matrix is its real trace, so the
scaling `(8 G)^(-1) (4 phi) = (1/2) G^(-1) phi` is exact and the one-copy
bound `Tr_R(G^(-1) phi) <= 1` passes through halved. QED

The script checks the halving on exact rational positive-definite pairs, with
positive definiteness certified by an exact LDL with strictly positive pivots,
and with two negative controls: dropping the off-diagonal term from the lift
changes the factor and the identity fails, and the diagonal part alone does not
recover `2 W`.

**Where the constants come from.** The halving above is what the three
majorization constants `201`, `802` and `3216` are built on, and section 4.5
proves the uniform sampler error bound for a diagonal majorized input,
derives the three constants, and identifies where they enter the ledgers.

### 4.3 The width boundary, and the piecewise repair

**Finding M03.1.** The rectangular Littlewood-Richardson split needs a
correction at the top of its range. For `Sigma = H_(m omega_g)(X)` the
decomposition of `V_(m,g) tensor V_(m,g)` indexes summands by partitions
`alpha`, `beta` inside an `m`-by-`min(g, k - g)` rectangle, and

```
c := max(alpha_1, beta_1)   runs over 1, ..., m,   not up to m / 2.
```

At `m = D` the pair `alpha` empty, `beta = (D)` has even size sum and `c = D`.
For `c` at least `D / 2` the unfactored two-shape split has width `2c`, or
`2c + 2` when parity-padded, which exceeds `D` and leaves the degree-`D`
admissible family of Definition 17.11.

**Theorem M03.3 (the repair, at no cost in the reported numbers).** Split by
regime.

1. For `1 <= c <= floor(D/2) - 1`, keep the two-shape split: its width is at
   most `2c + 2 <= D`, so it stays admissible.
2. For `floor(D/2) <= c <= m <= D`, apply the width-reduction identity (17.4)
   to each factor **before** taking the Hermitian
   symmetric square. That factors out `(m - c)` copies of `omega_g`, of width
   `m - c <= D`, and splits each factor into four shapes of width at most
   `c <= D`, all admissible.

By Lemma 16.8's exact identity

```
t_bi(g - c_r) + t_bi(g + c_r) = 2 t_bi(g) - 4 c_r^2,
```

summing over the columns of `alpha` and of `beta` gives net `A`-coefficient

```
[ c/2 + (1/2) * 1{m - c odd} - sum_r c_r(alpha)^2 - sum_r c_r(beta)^2 ] * A
    <= -(1/2) c A  <=  -(1/4) c A.
```

The script verifies that bound exhaustively, not on a sample: at `k = 5`,
`g = 2`, `m = 8` it enumerates every pair of partitions in the stated rectangle
whose size sum is even and which is not the empty pair, evaluates the exact
rational coefficient, and reports the worst case. The bound holds at every pair
and is **tight**: the extremal ratio is exactly `-1/2`, attained at `alpha`
empty, `beta = (2)`, `c = 2`. Under that convention the enumeration covers 534
unordered pairs, equivalently 1024 ordered ones, from the 45 partitions in the
rectangle; a different indexing convention changes those counts but not the
coefficient or the bound, and the script publishes the counts it used so a
reader can tell which convention produced them.

Of Lemma 16.8 the repair uses exactly one property: that `t_bi` is a quadratic
in `g` whose leading coefficient is `-2`. The script checks that the identity
holds for every such quadratic and fails as soon as the leading coefficient
moves, so no further property of `t_bi` is assumed. Since `floor(D/2)` is
astronomically large at the deployed parameter sets while the binding shortfall
optimum sits at small `e`, the negative exponent leaves every number reported
elsewhere unchanged to 0.00 bits.

### 4.4 The integral filtration that carries it through the descent

The remaining question is whether the lift survives the descent integrally. It
does, and the proof is a statement about one order and one map.

**Setup.** `Lambda_0 = H(M_1) tensor_{O_N} H(M_2)` with `H(M)` the Hermitian
part of `M tensor_R conj(M)`. The map

```
Xi( (a tensor conj b) tensor (c tensor conj d) ) = (a tensor c) tensor conj(b tensor d)
```

is `R`-balanced, so it induces an `O_N`-linear map from `Lambda_0` into the
Hermitian part of the big tensor square; on matrices it is the Kronecker
product. Both sides have the same `O_N`-rank, so `Xi` is rationally bijective.
It is not onto, and the next lemma says exactly how far off it is.

**Lemma M03.3' (the gap has exponent `p_2`, uniformly in the rank).** For free
`R`-lattices `M_1` and `M_2`, equal or not,

```
(2 - theta_1) * [ (M_1 tensor M_2) tensor conj(M_1 tensor M_2) ]^tau
    is contained in   Xi( H(M_1) tensor_{O_N} H(M_2) ),
```

where `2 - theta_1 = (1 - x)(1 - conj x)` is a totally positive generator of
the prime `p_2` above 2.

*Proof.* Take `R`-bases of `M_1` and `M_2`; each `L_nu` is `R`-free by
Lemma 20.10. Conjugation permutes the basis tensors of `M_i tensor conj(M_i)`,
with orbits `{(a, a)}` and `{(a, c), (c, a)}`, so each Hermitian part is a sum
of one copy of `O_N` per diagonal orbit and one copy of `R` per off-diagonal
orbit, the latter embedded as `y -> (y, conj y)`. The ambient lattice splits
into blocks indexed by a pair of orbits, one for each factor, and the big
involution preserves each block. Comparing the tensor product of the two
summands with the fixed part of their block gives three cases: diagonal against
diagonal is `O_N` against `O_N`, index 1; diagonal against off-diagonal is `R`
against `R`, index 1; and off-diagonal against off-diagonal is the map
`y tensor z -> (y z, y conj z)` from `R tensor_{O_N} R` into `R x R`. Writing
`f(X) = X^2 - theta_1 X + 1`, so that `R tensor_{O_N} R = R[X]/(f)`, the image
is the set of pairs congruent modulo `f'(x) = x - conj x`. That element
generates `P^2 = p_2 R` for `P = (1 - x)`, so the cokernel of the block is
`R / p_2 R`, of order 4 and killed by `p_2`, hence by `2 - theta_1`. Nothing in
the argument uses `M_1 = M_2`. QED

So the total index is `4` raised to the number of off-diagonal-by-off-diagonal
blocks, which grows with the rank while the exponent stays at the single prime
`p_2`. A separately reviewed intrinsic localization proof extends the containment
and index to arbitrary finitely generated projective factors over maximal
integer rings. For a quadratic CM extension with relative different ideal D, the
cokernel at each fixed-field prime is a direct sum of copies of the local
quotient by D, one for each off-diagonal-by-off-diagonal block. The
annihilator in the fixed-field ring is the contraction of D, provided
both ranks are at least two. This is a statement about the integral
map, not about an archimedean choice of basis or a full descent on
non-free ambient modules. The underlying Hermitian determinant-line class
also follows from the ideal norms of the determinant of the projective
factor and the determinant of the quadratic integer ring; this does not
choose a generator or a rational metric normalization.

The script computes the index as an exact determinant and compares it
against that prediction: at `R`-rank 2 there is one such block and the index is
`4`; at `R`-rank 3 there are nine and the index is `4^9 = 2^18`. It confirms
both at `n = 2` and `n = 4`, verifies the containment above vector by vector,
and carries the negative control that the unscaled ambient lattice is **not**
contained in the image, so the factor `2 - theta_1` is doing real work.

Two consequences worth stating. First, the failure of saturation is never used
integrally: the places where the argument needs the inclusion are rational or
archimedean, and the single integral step is the containment of the piece,
which is the pullback statement itself. Second, if some variant did need a form
integral on the image to be integral on the larger lattice, multiplying by
`(2 - theta_1)^2` makes it so at bounded cost -- at every place
`0 < (2 - theta_1)_v = 4 sin^2((2 l + 1) pi / (2 n)) < 4`, and the normalized
norm is `4^(1/N)` -- so this is a constant and never a factor exponential in
`m`.

**The order, which is where integrality is won or lost.** The pieces are the
unordered pairs `{alpha, beta}` of shapes, ordered by

```
( |alpha| + |beta| ,  then max ,  then min )
```

in the total order of the shape index set, which is itself ordered by
non-decreasing size.

**Lemma M03.4.** That order is a linear extension of domination: a pair that
dominates another never comes first. It also puts the empty pair first and
makes `{ |alpha| + |beta| >= e }` a final segment for every `e`.

*Proof.* A dominating pair is slotwise at least as large in some orientation,
and the index set is ordered by non-decreasing size, so its size sum is at
least as large. If the sums are equal then in the dominating orientation the
two sizes agree slotwise, and its `(max, min)` is lexicographically larger.
The two structural properties are immediate from the first key. QED

This is not a formality. Equal-size shapes can be incomparable as Young
diagrams, so an order extending diagram inclusion is not enough: a linear
extension of inclusion can place a dominating pair first, and then the step map
is no longer integral. The script carries the arithmetic witness. A unit upper
triangular change of basis puts a half-integral correction into the step map at
the first of two equal-size shapes; evaluated on the basis vector of the
second, the step map returns `1/4`. An order satisfying Lemma M03.4 is what
rules that out, and the script checks the order exhaustively at several sizes
and reproduces the quarter as a negative control.

**The step maps and the pullback.** The step map at a piece is
`R_{a,b} = (R_a tensor conj R_b, R_b tensor conj R_a)` for `a` distinct from
`b`, and `R_a tensor conj R_a` on a diagonal piece; on a Hermitian matrix `M`
it is `M -> A_a M conj(A_b)`, with `A_j` the integer matrix of the `j`-th step
of the factor filtration, so it is integral by inspection. Over a rank-two
module the `A_j` are the division-free transvectants, which carry integer
polynomials to integer polynomials; each is equivariant into its own
constituent and therefore supported on that constituent alone, and the script
confirms the rank of each equals the dimension of its target and that the
constituent dimensions sum to the square of the module rank.

The pullback piece `Xi^(-1)(W_s)` is the set of elements of `Lambda_0` killed
by every later step map. Three facts follow, and the first two are proofs
rather than computations.

- **It is saturated.** A step map is `O_N`-linear with target a torsion-free
  `O_N`-module, so its kernel is saturated: if a nonzero multiple of an element
  is killed, so is the element. An intersection of saturated submodules is
  saturated.
- **The projections the lift needs exist and are computable.** `O_N` is the
  ring of integers of a totally real field, hence a Dedekind domain, so a
  torsion-free finitely generated quotient is projective and the surjection
  onto it splits `O_N`-linearly. Lemma C.3(a) produces such a splitting in
  polynomial time over this Dedekind domain. The rounding width and error
  bound depend on the majorized form and the bi-shape numbers. The splitting
  affects the encoded forms and centers in Lemma D.3. A concrete cost
  bound must account for their bit lengths and the work of constructing
  and applying the splitting.
- **The kernel chain is exact.** By construction the kernel of the step map at
  a piece, restricted to that piece, is the previous piece.

**Lemma M03.5 (the sign rule).** `R_s Xi sigma = (-1)^(|a| + |b|) R_s Xi`,
where `sigma` is the swap of the two Hermitian factors of `Lambda_0`.

*Proof.* `Xi` intertwines `sigma` with the swap of the big tensor square, and
the `j`-th step map carries the sign `(-1)^j` under interchange of the two
tensor factors, which is the sign hypothesis that Lemma 21.9(b) uses. The two
signs multiply, and their product is `(-1)^(|a| + |b|)`. QED

The script does not take this on trust: it evaluates both sides on every basis
vector of `Lambda_0` at `(m, n) = (1, 2), (1, 4)` and `(2, 2)`.

**Lemma M03.6 (the symmetrized lift).** Let `l_s(chi) = chi . R_s . Xi . pr_s`
for an integral splitting `pr_s`, and set

```
theta_s(chi)(y, z) = l_s(chi)(y tensor z + z tensor y),   that is   theta_s(chi) = l_s(chi) . (1 + sigma).
```

Then `theta_s(chi)` is `O_N`-valued, symmetric, and on the piece itself equals
`(1 + sign(a) sign(b)) ` times the step map: twice it on the pieces of even
size sum, which are exactly the pieces that carry symmetric forms, and zero on
the odd ones. Hence condition (ii) of the filtered-space definition holds with
factor 1, and `theta_s` is injective.

*Proof.* Integrality is inherited from `l_s`. Symmetry holds because
`sigma^2 = 1`. On the piece the splitting is the identity, so `l_s` is
`chi . R_s . Xi` there, and Lemma M03.5 turns composition with `(1 + sigma)`
into multiplication by `1 + (-1)^(|a| + |b|)`. The difference
`theta_s - 2 iota_s` therefore vanishes on the piece and lies in the later part
of the filtration, which is what condition (ii) asks. QED

The symmetrization is needed and not cosmetic: an arbitrary integral splitting
need not commute with the swap, so the unsymmetrized composite need not be a
symmetric form. The script checks the doubling and the vanishing directly from
the sign rule, before any splitting is fixed, so the conclusion does not depend
on which splitting a reader chooses.

### 4.5 The majorization constants the cost ledgers consume

The ledgers in modules 04 and 06 refer to `201`, `802` and `3216`. The
derivation of these constants uses one rounding step and two products. The
table below distinguishes checks of the integer ceilings from the terms
charged in the ledgers.

**Uniform sampler bound.** For an input shape of complex dimension `d_mu`,
use the restriction of the tensor metric `T tensor conj(T)` on the Hermitian
real form, denoted `T_H`. Let `(phi,G,s)` be a diagonal majorized input with
`Tr(G_v^(-1) phi_v) <= 1` at every place and `G_v(p,conj(p)) <= s` for
independent unit bi-flags `p = a tensor conj(b)`. With the sampling metric
`S_v = 17 N G_v`, an exact Gaussian draw satisfies

```
|error_v(z tensor conj z)| <= tau_i T_{mu_i,w}(z, z),
    tau_i = Theta_sq(N) d_{mu_i} sqrt(s_i),
    Theta_sq(N) = sqrt(17/(2 pi)) N (1 + sqrt(2 ln(4.04 N)))
```

simultaneously for every vector and place with probability at least `3/4`.
To prove this, average the rank-one projectors on the unit flags of the
shape under its compact unitary group. The representation is irreducible,
so the average is `I/d_mu`. Independent choices give the product average
`I/d_mu^2` on the complexified Hermitian space. Averaging the majorization
inequality gives `Tr(T_H^(-1) G_v) <= d_mu^2 s`. The trace is the same on
the real form and its complexification.

On the normalized codifferent times the Hermitian lattice, use the
integral form `b = 2 tr(phi)` with `tr = Tr_{E/Q}/N`. This is integral
because Lemma 15.2(b) gives `2 O^sharp` contained in `O`, so
`2 (O^sharp)^2` is contained in the normalized trace dual `O^sharp`.
The trace pairing identifies its integer dual with the shape's integral
dual as in Lemma 19.2(a). With `S` the mean of the `S_v`, one has
`Tr(S^(-1) b) <= 2/17 < 1/(4 ln 8)`, as required by Definition 9.5 at
tolerance `1/4`. Lemma A.5 at `x = 6` bounds the nonzero primal Gaussian
mass by `2 exp(-6)`. Its trace and operator-norm condition follows from
`sqrt(2/17) (1 + sqrt(12)) < sqrt(2 pi)` and the integral minimum of `b`.
Lemma A.2(a) then bounds the unshifted to shifted dual mass ratio by
`(1 + 2 exp(-6))/(1 - 2 exp(-6)) < 1.010`.

In the global dual norm `mean_v S_v^*`, the operator representing the
quadratic test `T_H,v^*` has trace `N Tr(S_v T_H,v^(-1))`, at most
`17 N^2 d_mu^2 s`. Its operator norm is at most its trace. Applying
Lemma A.2(b) with `x = ln(4.04 N)` bounds the full dual error norm at
each place by `Theta_sq(N) d_mu sqrt(s)` with failure probability at
most `1.010 exp(-x)`. Summing over the `N` places gives the claimed
failure bound. Dual Cauchy-Schwarz applies to every `z` since
`||z tensor conj(z)||_{T_H} = T(z,z)`.

**Acceptance and expected calls.** Given the single upward-rounded scale
`X_i` of Step 1, accept an input only if its dual error norm is at most
`X_i/4` at every place. Squaring this test and taking a Schur complement
expresses it as exact positive semidefiniteness over the places. The same
scale sets the threshold and the window, so this introduces no second
rounding factor. The Gaussian-oracle tolerance leaves conditional pass
probability at least `1/2` per attempt, which gives at most two calls per
accepted input in expectation. The pair of accepted forms therefore needs
no enlarged error threshold. A cost bound using this result must account
for the exact tests and retries at each use.

**Step 1: the rounding window.** Section 4.1 gives
`Phi_{i,w}(z, z) = 2 xi_{i,v}(z tensor conj z)`, and the sampler's output is
`xi_i = X_i Tr + error`, so

```
Phi_{i,w} = 2 X_i T_{mu_i,w} + 2 (error),      |2 (error)| <= (X_i/2) T.
```

The choice `X_i >= 4 tau_i` makes the acceptance threshold at least `tau_i`.
Every form that passes the test above satisfies

```
(3/2) X_i T  <=  Phi_{i,w}  <=  (5/2) X_i T.
```

`X_i` is snapped to ten dyadic bits, so it lies in
`[4 tau_i, (1025/1024) * 4 tau_i]`: the lower end is what the window needs,
the upper end is what the snapping costs. The script checks that the full
error budget `tau` fits the window at `X = 4 tau` and can exceed it at
`X = 3 tau`.

**Step 2: the off-diagonal pairing, where the trace is exactly one.** On the
off-diagonal space the form is the relative trace of the tensor product of the
two lifts, which doubles the real part, and the space has `O_N`-rank
`2 d_{mu_1} d_{mu_2}`. Against the metric

```
G_v = s T_{Sigma,v},    s = (2 d_{mu_1} d_{mu_2}) (5/2)^2 X_1 X_2
```

the trace of the top of the window is **exactly** 1, because the rank factor
in `s` is precisely the rank the trace sums over. The script computes that
identity and, as a control, computes what the trace becomes if the rank factor
is dropped, which exceeds 1.

**Step 3: the three integers.** Substituting the snapped scales,

```
s <= 2 * (25/4) * 16 * (1025/1024)^2 * Theta_sq(N)^2
       * d_{mu_1}^2 d_{mu_2}^2 sqrt(s_1 s_2)
```

and `2 * (25/4) * 16 = 200` exactly. So the leading integer is the smallest
integer above `200 (1025/1024)^2 = 200.3908...`, which is **201**. The
one-copy product is `800 (1025/1024)^2 = 801.563...`, under **802**. The
two-copy product takes a third snapped scale, so it is
`3200 (1025/1024)^3 = 3209.384...`, under **3216**. `201` and `802` are the
tightest integer ceilings of their products; `3216` is `16 * 201`, chosen so
that the two-copy constant is a fixed multiple of the base rather than for
tightness, and it clears its product with room.

**Where each one is consumed.** Stated by file, stable symbol anchor, and line,
so the mapping from this derivation to the priced inequalities is explicit:

| constant | consumed at |
| :--- | :--- |
| `201` | `modules/04_rankl_section22_descent/verify_rankl_section22_descent.py` (`c_201_h_iv` at `:2393` as `ln(201)/2` inside the off-diagonal sesquilinear term, checked at `c_201` `:2429`); `modules/06_mldsa_and_msis/verify_mldsa_and_msis.py` (`c_201_h` at `:2142` and `lead_const_2` at `:2269`) for the same two roles |
| `802` | `.../verify_rankl_section22_descent.py` (`c_802` at `:2430`) and `.../verify_mldsa_and_msis.py` (`lead_const_3` at `:2270`), for the one-copy product |
| `3216` | `.../verify_rankl_section22_descent.py` (`c_3216` at `:2432`) and `.../verify_mldsa_and_msis.py` (`lead_const_4` at `:2271`), for the two-copy product |

**Two-copy comparison.** The ledgers check `3216` against the cubed
product and use the half-logarithm of that product (`two_copy_half_log`) in the
comparisons at `verify_rankl_section22_descent.py:2457` and
`verify_mldsa_and_msis.py:2193`. The script records the increase over
the former squared expression:

```
ln(3200 (1025/1024)^3)/2 - ln(3200 (1025/1024)^2)/2 = ln(1025/1024)/2
                                                    = 0.000488...  nats
```

For a sum bounded entirely by off-diagonal expressions, the comparison
follows term by term from `3200 (1025/1024)^3 < 16 * 201`. For an explicit
sum containing diagonal terms, the comparison also checks those terms.

### 4.6 Transporting the Stage 2 hypotheses to bi-shapes

Section 4.4 carried the filtration through the descent integrally. The
question a reader of the manuscript will ask next is different: the local flag
equations of Stage 2 are stated for a compact group acting irreducibly on a
real form, and an off-diagonal bi-shape space is neither real nor irreducible
under the obvious group. Four statements close that, and all four are proved
here.

**(1) Routing.** Stage-2 descent runs only on the diagonal rectangular
spaces. Off-diagonal bi-shapes never enter it as ambient spaces; they appear
only as passive input quadratic forms produced by the rectangular split of
section 4.3. So the local flag equations are never asked to hold on an
off-diagonal space in the first place, and the remaining three statements
concern only what the diagonal argument needs from them.

**(2) The quadratic identity survives independent flags.** On a diagonal space
Stage 2 uses `Q(p, p) = psi(p)^2` at a rank-one flag `p`. On a bi-flag
`a tensor conj b` the extension of Section 17 is **`C`-bilinear**, not
sesquilinear: it does not conjugate the complex scalar. Under that extension
the character at a bi-flag is the square of the inner product and the
quadratic form its fourth power, so the identity holds for **every**
independent pair, including an orthogonal one where both sides vanish.

A conjugating extension would see the fourth power of the **modulus** where
the bilinear one sees the fourth power of the inner product. Those two agree
exactly when the fourth power is real and nonnegative, that is when the inner
product is real **or purely imaginary** -- so the separation is *not* "every
non-real inner product", and a claim to that effect would be wrong. The
script checks the identity on four exact Gaussian-rational pairs: one whose
inner product is neither real nor purely imaginary, one purely imaginary, one
orthogonal, and one generic. The two extensions separate on two of them and
agree on the other two, which is what the check reports. What the control
establishes is that the two extensions are genuinely different maps, which is
why Section 17's bilinear choice has to be read as stated rather than assumed
to be the sesquilinear one.

**(3) The lower bound is only ever invoked at real flags.** The
three-quarters bound on the character appears solely at rank-one flags fixed
by the conjugate-transpose involution, and such a flag forces the two unit
vectors to agree up to sign. There the character has modulus exactly one. So
the vanishing in (2) at an orthogonal pair is not a case the bound is ever
applied to, and is not a counterexample to it. The script enumerates the
flags at rank three, confirms modulus one at every fixed flag and exhibits a
non-fixed flag where the character vanishes.

**(4) Irreducibility, restored by one extra symmetry.** For distinct shapes
the complexified off-diagonal space splits into **two** summands under the
product unitary group, inequivalent because the two factors are exchanged. So
the irreducibility hypothesis of the two cited lemmas fails for that group.
The swap of the two shapes exchanges the summands, so the semidirect product
of the unitary group with the swap acts irreducibly, and the unit bi-flag cone
is a single orbit of it. The invariant subspaces under the product group are
the four sums of isotypic pieces; of those, only the zero space and the whole
space are stable under the swap, which the script checks by enumeration. On a
diagonal space there is one summand and the product group already suffices,
which is why the extension appears exactly on the off-diagonal pieces.

**The flag characterization, in two steps.** The replacement for the diagonal
flag characterization concerns a nonzero Hermitian tensor `y` on the
rectangular shape `V = V_{m,g}(K)`. Reorder the factors of `y tensor y` to
obtain `Y` in `(V tensor V) tensor conj(V tensor V)`. Write `C = V_{2m,g}(K)`
for the Cartan component of `V tensor V`. By Theorem 21.2(a,b) of the
anchored manuscript, swapping the two `V` factors acts on component `alpha`
by `(-1)^|alpha|`. Swapping both tensor pairs at once leaves `Y` fixed,
so all components with odd total size `|alpha| + |beta|` vanish.
The hypothesis kills all even-total-size components other than the Cartan
pair. Consequently `Y` lies in `C tensor conj(C)`.

*Step one, the exterior square.* Diagonalize `y` over `K` as a sum of
`c_i (z_i tensor conj(z_i))` with nonzero `c_i` in the fixed field and
linearly independent `z_i`. Project the first tensor pair of `Y` to the
exterior square. The result vanishes because `C` is symmetric. Its term at
the ordered pair `(i,j)` is `c_i c_j (z_i wedge z_j)` tensored with
`conj(z_i tensor z_j)`. The latter tensors are linearly independent, so
every `z_i wedge z_j` vanishes. The support therefore has just one vector.
The script illustrates this projection on tensors of rank one and two and
on a two-term expression with dependent support.

*Step two, the Cartan component.* Now `y = c (z tensor conj(z))` and `Y` is
`c^2 (z tensor z) tensor conj(z tensor z)`. Project the first factor to
the quotient `(V tensor V)/C`. The projected tensor is zero and its second
factor is nonzero. Hence `z tensor z` belongs to `C`. The highest-weight
orbit criterion of Theorem 21.2(c), applied over `K`, implies that `z` is
a flag vector. Thus `y` is a scalar multiple of a diagonal flag, as
required when applying the vanishing of the form in Proposition 22.6.

The script illustrates the second step with binary quadratics. For
`V = Sym^2(K^2)`, the Cartan component has dimension 5 inside a symmetric
square of dimension 6. The discriminant `x1^2 - 4 x0 x2`, viewed as a
linear functional on the symmetric square, cuts out that component. In
this example,

```
z tensor z lies in the target  <=>  the discriminant vanishes at z
                              <=>  z is proportional to a square.
```

The fixtures check invariance under selected unimodular substitutions and
check the discriminant on explicit squares and nonsquares. The generator
`e_1 e_2` has nonzero discriminant even though `y` has Hermitian rank one.

### 4.7 Scope, and what the consuming modules gate on

**Proved here.** For `K = Q(zeta_2n)` with `n = 2^r` at least 2, over a free
ambient `R`-module whose determinant is a positive rational independent of the
place: the off-diagonal conjugate-invariant sesquilinear pairs admit an
integral `R`-Hermitian lift (4.1); the two-copy Cartan split evaluates with
the same sign at every CM place and halves the stage trace (4.2); the
rectangular split stays inside the admissible family under the piecewise
repair, at a net exponent cost of at most `-(1/2) c` (4.3); the integral
filtration is integral piece by piece in the sum-graded order, its pullbacks
are saturated, and the symmetrized lift doubles the step map on exactly the
pieces that carry symmetric forms (4.4); and the Stage 2 local hypotheses
transport to the bi-shape representation (4.6). The constant calculation
(4.5) uses the uniform sampler bound for the stated majorized inputs and
the exact acceptance test.

**What that does and does not amount to.** Taken together these are the
ingredients the off-diagonal construction needs, each proved at the stated
scope. They are not a proof that the full descent terminates with the claimed
bound: that argument runs in the modules that drive the induction, and this
module supplies no cost row of its own. A reader should read this section as
closing the integral and local-hypothesis gaps that the off-diagonal route
would otherwise leave open, not as certifying an end-to-end result.

**Scope of the proof.** Two cases lie outside the argument given here.

- **Odd conductor.** For a cyclotomic field of odd conductor there is no unit
  of the ring squaring to `-1`, so `j_im` does not exist. A scaled integral
  pairing identity follows for any nonzero trace-zero integral element,
  but its positive scaling factor can vary by place and need not be a unit.
  The original unscaled lift and archimedean stage bounds remain unresolved.
- **A non-free ambient module.** The integral tensor containment and index
  of Lemma M03.3' extend to projective factors by local freeness. This removes
  that particular algebraic obstacle. Global integral shape maps, the
  determinant-line metric requirements and the finite arithmetic interface
  still need justification before extending the full closure contract.

**Which of those two the localization remark in Section 4.4 touches, and in what way.** The
localization remark after Lemma M03.3' describes the integral tensor containment, the
canonical quotient of `Xi` and an intrinsic determinant-line class for
projective factors without the global freeness premise
of Lemma M03.3'. It would be easy to read that remark as closing both boundaries
above. It does not, and the two bullets fail for different reasons, so it is
worth saying which is which.

The quotient and containment results are statements about the **integral
map**: what `coker Xi` is, and what annihilates it. The odd-conductor bullet
is not about that map. It is about the **division-free two-term lift**,
`Phi = b(z,w) - j_im b(z, j_im w)`, which needs `j_im` in order to be written
down at all. What exists at odd conductor is the scaled
pairing identity named in the bullet above, and that is a different object:
its scaling factor can vary by place and need not be a unit, which is
precisely why the unscaled lift does not follow from it.

The non-free bullet is the one those observations speak to, and as that bullet
says, they weaken it rather than remove it. Determinant-line normalization does not help
with the part that is still missing, because exact determinant normalization does
not control individual lengths -- a determinant-one form can have arbitrarily
short vectors -- so the archimedean stage margin remains an independent
hypothesis of the contract below rather than a consequence of any of this.

Accordingly **the contract is unchanged**, and no extension of it is assumed
anywhere in this release.

**The contract.** Prose is not what the other modules read. This module's
verifier publishes a machine-readable block at the top level of its JSON:

```
"off_diagonal_cm_closure": {
  "proved_in_this_release": true,
  "ring_scope": "power_of_two_cyclotomic_Z_zeta_2n_n_ge_2",
  "ambient_module_scope": "free_R_module_with_rational_place_independent_det",
  "verified_ranks_example": [3, 5, 7, 9]
}
```

The flag records the closure result with the stated algebraic scope. The
verifier requires all checks in this section to pass. A cost row using the
contract must also establish its own hypotheses, including a certified
stage margin and, when using section 4.5, its input, acceptance and cost
accounting conditions.
The sibling block `off_diagonal_cm_closure_scope_notes` records these
limitations in machine-readable form.

## What is proved and what is not

- Section 1 is an exact count, with the caveat above on what it does and does not
  imply about cost.
- Section 2 covers the unweighted primal Module-LWE lattice (`det(B) = q^m`) and
  its Kannan graph extension. The unweighted primal basis identity is general in
  the matrix, the rank and the modulus, and for any free primal basis `B` and
  nonzero rational weight `w` the block extension splits freely with signed
  determinant `det(B) w` and Hermitian Gram determinant `|det(B) w|^2` (`q^m w`,
  magnitude `|q^m w|`, and `q^(2m) w^2` on the unweighted Module-LWE graph
  extensions used with `w > 0` in `Module 05` and `Module 06` Section 1); the
  three tested instances are spot checks of general facts. Coordinate-weighted
  `Module-SIS` lattices and general dualised modules require separate freeness
  and place-independent rational-determinant certificates (such as the
  coordinate-weighted `Module-SIS` primal and trace-dual certificates proved in
  `Module 06` `Theorem M06.5(a)`).
- Section 4 is proved in general within the scope stated in 4.7: power-of-two
  conductor at degree at least 2, free ambient module, rational
  place-independent determinant. Odd conductor and a non-free ambient module
  fall outside the proof given here. Section 4.5 proves the uniform error
  bound for diagonal majorized inputs in its stated metric. Cost rows that
  use the resulting constants must satisfy its input and acceptance
  conditions. The algebraic closure argument is independent of the
  rounding. Separately, the
  indices of the step images depend on the integral normalization chosen for
  the step maps, and nothing consumes them.
- Section 3 is proved in general, for one squaring step: the criterion is exact,
  and the verdict at all three targets follows from two Weyl dimension
  evaluations each. The closed form for the size of the shortfall is proved for
  the rank-two family, where the verifier checks every `D` from 1 to 39 by two
  independent routes, and is not claimed elsewhere. None of it is a statement
  about the induction as a whole, a lower bound against the result, or evidence
  that the result is wrong.

Nothing in this module is heuristic. Nothing in it depends on floating-point
arithmetic: every quantity is an integer or an exact rational.

## How to run

From the repository root:

```
OMP_NUM_THREADS=1 PYTHONHASHSEED=0 python3 -I -B -O -W error \
  modules/03_cm_bishape_part3/verify_cm_bishape_part3.py
```

It recomputes every check from scratch, verifies exact UTF-8 LF byte-for-byte
agreement with the committed `stdout.json` in this directory (replaying
identically on Linux x86-64 and macOS arm64), and prints a one-line `OK`
summary (pass `--write-stdout` to regenerate `stdout.json`, or `--out <path>`
to write the JSON report to a separate path).

## Pointers

- Specific algebraic pitfalls and failed naive shortcuts: [OBSTRUCTIONS.md](../../frontier/OBSTRUCTIONS.md)
- Potential improvements and open directions:
  [POTENTIAL_IMPROVEMENTS.md](../../frontier/POTENTIAL_IMPROVEMENTS.md)
