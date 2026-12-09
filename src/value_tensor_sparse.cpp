// src/value_tensor_sparse.cpp
//
// Pure L0 sparse, full, spdiags, and ichol operations over numkit::Value.

#include <numkit/value/tensor_ops.hpp>

#include <keel/algo.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit {

Value sparse(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 1u, 6u, "sparse");
    if (args.size() == 1u)
        return args[0];
    if (args.size() == 2u) {
        const keel::usize M = argcheck::arrayDim(args[0], "sparse");
        const keel::usize N = argcheck::arrayDim(args[1], "sparse");
        return Value::matrix(M, N, ValueType::DOUBLE, mr);
    }
    const Value &vi = args[0];
    const Value &vj = args[1];
    const Value &vv = args[2];
    const keel::usize ni = vi.numel();
    const keel::usize nj = vj.numel();
    const keel::usize nv = vv.numel();
    const keel::usize len = keel::max({ni, nj, nv});
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> iv = vi.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> jv = vj.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> vvRef = vv.viewDouble(scratch);
    keel::usize M = 0u, N = 0u;
    for (keel::usize k = 0u; k < ni; ++k) {
        const keel::i64 r = keel::as<keel::i64>(iv[k]);
        if (r > keel::as<keel::i64>(M)) M = keel::as<keel::usize>(r);
    }
    for (keel::usize k = 0u; k < nj; ++k) {
        const keel::i64 c = keel::as<keel::i64>(jv[k]);
        if (c > keel::as<keel::i64>(N)) N = keel::as<keel::usize>(c);
    }
    if (args.size() >= 5u) {
        M = argcheck::arrayDim(args[3], "sparse");
        N = argcheck::arrayDim(args[4], "sparse");
    }
    Value out = Value::matrix(M, N, ValueType::DOUBLE, mr);
    keel::f64 *od = out.doubleDataMut();
    for (keel::usize k = 0u; k < len; ++k) {
        const keel::usize r = keel::as<keel::usize>(iv[(ni == 1u) ? 0u : k]);
        const keel::usize c = keel::as<keel::usize>(jv[(nj == 1u) ? 0u : k]);
        const keel::f64 val = vvRef[(nv == 1u) ? 0u : k];
        if (r >= 1u && r <= M && c >= 1u && c <= N)
            od[(r - 1u) + (c - 1u) * M] += val;
    }
    return out;
}

Value full(const Value &x, keel::Allocator *mr)
{
    (void)mr;
    return x;
}

void spdiags(keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::checkNargin(args.size(), 1u, 4u, "spdiags");
    keel::ArenaTemp scratch = keel::get_scratch(mr);

    if (args.size() <= 2u) {
        const Value &A = args[0];
        const keel::ArrayRef<keel::f64> av = A.viewDouble(scratch);
        const keel::i64 m = keel::as<keel::i64>(A.dims().rows());
        const keel::i64 n = keel::as<keel::i64>(A.dims().cols());
        const keel::i64 pLen = keel::min(m, n);

        keel::Array<keel::i64> diags(scratch.allocator());
        if (args.size() == 1u) {
            for (keel::i64 k = -(m - 1); k <= n - 1; ++k) {
                bool anyNz = false;
                const keel::i64 iStart = keel::max(keel::i64{0}, -k);
                const keel::i64 iEnd = keel::min(m - 1, n - 1 - k);
                for (keel::i64 i = iStart; i <= iEnd; ++i) {
                    const keel::i64 j = i + k;
                    if (av[keel::as<keel::usize>(i + j * m)] != 0.0) {
                        anyNz = true;
                        break;
                    }
                }
                if (anyNz) diags.push_back(k);
            }
        } else {
            const Value &dVal = args[1];
            const keel::ArrayRef<keel::f64> dv = dVal.viewDouble(scratch);
            diags.resize(dv.size());
            for (keel::usize idx = 0u; idx < dv.size(); ++idx)
                diags[idx] = keel::as<keel::i64>(dv[idx]);
        }

        const keel::usize numD = diags.size();
        Value B = Value::matrix(keel::as<keel::usize>(pLen), numD, ValueType::DOUBLE, mr);
        keel::f64 *bd = B.doubleDataMut();
        for (keel::usize col = 0u; col < numD; ++col) {
            const keel::i64 k = diags[col];
            const keel::i64 iStart = keel::max(keel::i64{0}, -k);
            const keel::i64 iEnd = keel::min(m - 1, n - 1 - k);
            for (keel::i64 i = iStart; i <= iEnd; ++i) {
                const keel::i64 j = i + k;
                const keel::i64 rowB = (m >= n) ? j : i;
                if (rowB >= 0 && rowB < pLen)
                    bd[keel::as<keel::usize>(rowB) + col * keel::as<keel::usize>(pLen)] =
                        av[keel::as<keel::usize>(i + j * m)];
            }
        }
        if (!outs.empty()) outs[0] = keel::move(B);
        if (outs.size() >= 2u && args.size() == 1u) {
            Value dOut = Value::matrix(numD, 1u, ValueType::DOUBLE, mr);
            keel::f64 *dd = dOut.doubleDataMut();
            for (keel::usize idx = 0u; idx < numD; ++idx)
                dd[idx] = keel::as<keel::f64>(diags[idx]);
            outs[1] = keel::move(dOut);
        }
        return;
    }

    const Value &B = args[0];
    const Value &dVal = args[1];
    keel::i64 m = 0, n = 0;
    Value out;
    if (args.size() == 3u) {
        const Value &Aold = args[2];
        m = keel::as<keel::i64>(Aold.dims().rows());
        n = keel::as<keel::i64>(Aold.dims().cols());
        out = Value::matrix(keel::as<keel::usize>(m), keel::as<keel::usize>(n), ValueType::DOUBLE, mr);
        Aold.copyAsDouble(out.doubleDataMut());
    } else {
        m = keel::as<keel::i64>(argcheck::arrayDim(args[2], "spdiags"));
        n = keel::as<keel::i64>(argcheck::arrayDim(args[3], "spdiags"));
        out = Value::matrix(keel::as<keel::usize>(m), keel::as<keel::usize>(n), ValueType::DOUBLE, mr);
    }

    keel::f64 *od = out.doubleDataMut();
    const keel::i64 bRows = keel::as<keel::i64>(B.dims().rows());
    const keel::i64 bCols = keel::as<keel::i64>(B.dims().cols());
    const keel::ArrayRef<keel::f64> dv = dVal.viewDouble(scratch);
    const keel::ArrayRef<keel::f64> bv = B.viewDouble(scratch);
    const keel::usize numD = dv.size();
    for (keel::usize col = 0u; col < numD && keel::as<keel::i64>(col) < bCols; ++col) {
        const keel::i64 k = keel::as<keel::i64>(dv[col]);
        const keel::i64 iStart = keel::max(keel::i64{0}, -k);
        const keel::i64 iEnd = keel::min(m - 1, n - 1 - k);
        for (keel::i64 i = iStart; i <= iEnd; ++i) {
            const keel::i64 j = i + k;
            const keel::i64 rowB = (m >= n) ? j : i;
            const keel::f64 val = (rowB >= 0 && rowB < bRows)
                                   ? bv[keel::as<keel::usize>(rowB + keel::as<keel::i64>(col) * bRows)]
                                   : 0.0;
            od[keel::as<keel::usize>(i + j * m)] = val;
        }
    }
    if (!outs.empty()) outs[0] = keel::move(out);
}

Value ichol(const Value &A, const Value & /*opts*/, keel::Allocator *mr)
{
    const keel::usize n = A.dims().rows();
    if (n != A.dims().cols())
        throw Error("ichol: input matrix must be square",
                    0, 0, "ichol", "", "numkit:ichol:notSquare");
    Value L = Value::matrix(n, n, ValueType::DOUBLE, mr);
    keel::f64 *ld = L.doubleDataMut();
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> av = A.viewDouble(scratch);
    for (keel::usize j = 0u; j < n; ++j) {
        for (keel::usize i = j; i < n; ++i)
            ld[i + j * n] = av[i + j * n];
    }
    for (keel::usize k = 0u; k < n; ++k) {
        keel::f64 lkk = ld[k + k * n];
        if (lkk <= 0.0)
            throw Error("ichol: encountered nonpositive pivot",
                        0, 0, "ichol", "", "numkit:ichol:nonposPivot");
        lkk = keel::sqrt(lkk);
        ld[k + k * n] = lkk;
        for (keel::usize i = k + 1u; i < n; ++i) {
            if (ld[i + k * n] != 0.0)
                ld[i + k * n] /= lkk;
        }
        for (keel::usize j = k + 1u; j < n; ++j) {
            const keel::f64 ljk = ld[j + k * n];
            if (ljk == 0.0) continue;
            for (keel::usize i = j; i < n; ++i) {
                if (ld[i + j * n] != 0.0)
                    ld[i + j * n] -= ld[i + k * n] * ljk;
            }
        }
    }
    return L;
}

} // namespace numkit
