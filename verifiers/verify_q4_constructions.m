// Magma transcription of verify_codetables_q4.py (not executed by the author) for the new q = 4 code
// and its two derived codes (4-5 -> 5 on codetables.de):
//   1. [[11, 3, 5]]_4 (pure F_16-linear non-GRS quantum MDS)
//   2. [[11, 2, 5]]_4 (pure F_4-linear stabilizer code)
//   3. [[12, 3, 5]]_4 (degenerate/impure F_4-linear stabilizer code)

F16<a> := GF(16); // Default Conway/primitive polynomial a^4 + a + 1 = 0
assert a^4 + a + 1 eq 0;

// Map integer encoding sum c_b 2^b -> F_16 element
function ToF16(x)
    return (x mod 2) + ((x div 2) mod 2)*a + ((x div 4) mod 2)*a^2 + ((x div 8) mod 2)*a^3;
end function;

// 1. [[11, 3, 5]]_4: Hermitian self-orthogonal [11, 4, 8]_16 MDS code
A11_int := [
    [1,  1,  1,  1,  1,  1,  1],
    [1,  2,  8, 15,  3, 14,  9],
    [1,  8, 15,  2, 14,  9,  3],
    [1, 15,  2,  8,  9,  3, 14]
];
A11 := Matrix(F16, 4, 7, [ToF16(x) : x in &cat A11_int]);
G11 := HorizontalJoin(IdentityMatrix(F16, 4), A11);
C11 := LinearCode(G11);

// Check Hermitian self-orthogonality G11 * G11^dagger == 0
G11_conj := Matrix(F16, 4, 11, [x^4 : x in Eltseq(G11)]);
assert IsZero(G11 * Transpose(G11_conj));
assert Dimension(C11) eq 4;
assert MinimumWeight(C11) eq 8;
C11_dual := Dual(LinearCode(G11_conj)); // Hermitian dual
assert MinimumWeight(C11_dual) eq 5;
// Verify strictly non-GRS: Schur-square dimension == 10 (vs 7 for GRS)
sq_rows := [];
for i in [1..4] do
    for j in [i..4] do
        Append(~sq_rows, [G11[i, c] * G11[j, c] : c in [1..11]]);
    end for;
end for;
assert Rank(Matrix(F16, 10, 11, &cat sq_rows)) eq 10;
printf "Verified [[11, 3, 5]]_4: Hermitian self-orthogonal [%o, %o, %o]_16, dual distance %o, Schur-square dim 10 (non-GRS)\n",
       Length(C11), Dimension(C11), MinimumWeight(C11), MinimumWeight(C11_dual);

// 2. [[11, 2, 5]]_4: pure F_4-linear 9 x 22 symplectic stabilizer S_9 = S_8 (+) <v_9>
// Subfield F_4 = {0, 1, w = a^5 = a^2 + a, w^2 = a^10 = a^2 + a + 1}; basis {1, a} of F_16 / F_4.
F4<w> := GF(4);
assert w^2 + w + 1 eq 0;

function F16ToF4Pair(z)
    // z = X + a*Z with X, Z in F_4
    f4_in_f16 := [F16!0, F16!1, a^5, a^10];
    f4_elts   := [F4!0,  F4!1,  w,   w^2];
    for ix in [1..4] do
        for iz in [1..4] do
            if f4_in_f16[ix] + a*f4_in_f16[iz] eq z then
                return f4_elts[ix], f4_elts[iz];
            end if;
        end for;
    end for;
    error "Decomposition failed";
end function;

rows_S8 := [];
for r in [1..4] do
    for mult in [F16!1, a] do
        xs := []; zs := [];
        for j in [1..11] do
            x, z := F16ToF4Pair(mult * G11[r, j]);
            Append(~xs, x); Append(~zs, z);
        end for;
        Append(~rows_S8, xs cat zs);
    end for;
end for;

X9 := [w^2, 0, w^2, 1, 0, 1, 0, 0, w, 0, 0];
Z9 := [w^2, 0, w,   0, 0, 0, 0, 0, w^2, 0, 0];
S9 := Matrix(F4, 9, 22, &cat (rows_S8 cat [X9 cat Z9]));

// Verify rank 9, symplectic self-orthogonality, and pure distance 5 (all C(11,4)=330 4-ququad submatrices rank 8)
assert Rank(S9) eq 9;
X_mat := Submatrix(S9, 1, 1, 9, 11);
Z_mat := Submatrix(S9, 1, 12, 9, 11);
assert IsZero(X_mat * Transpose(Z_mat) + Z_mat * Transpose(X_mat));
for S in Subsets({1..11}, 4) do
    cols := Sort(SetToSequence(S));
    sub := Submatrix(S9, [1..9], cols cat [c + 11 : c in cols]);
    assert Rank(sub) eq 8;
end for;
printf "Verified [[11, 2, 5]]_4: pure F_4-linear 9 x 22 symplectic stabilizer, all 330 4-ququad ranks == 8\n";

// 3. [[12, 3, 5]]_4: degenerate F_4-linear 9 x 24 stabilizer S_8 (+) <Z_12>
rows_S12 := [row[1..11] cat [F4!0] cat row[12..22] cat [F4!0] : row in rows_S8];
Z12 := [F4!0 : i in [1..23]] cat [F4!1];
S12 := Matrix(F4, 9, 24, &cat (rows_S12 cat [Z12]));
assert Rank(S12) eq 9;
X12 := Submatrix(S12, 1, 1, 9, 12);
Z12m := Submatrix(S12, 1, 13, 9, 12);
assert IsZero(X12 * Transpose(Z12m) + Z12m * Transpose(X12));
// Verify logical distance d(S_12^perp \ S_12) == 5:
// Every weight <= 4 vector in S_12^perp must lie in <Z_12> (hence rank 7 if 12 in S, else rank 8).
for S in Subsets({1..12}, 4) do
    cols := Sort(SetToSequence(S));
    sub := Submatrix(S12, [1..9], cols cat [c + 12 : c in cols]);
    expected_rank := (12 in S) select 7 else 8;
    assert Rank(sub) eq expected_rank;
end for;
printf "Verified [[12, 3, 5]]_4: degenerate F_4-linear 9 x 24 stabilizer, all 495 4-ququad ranks verified (d = 5)\n";
