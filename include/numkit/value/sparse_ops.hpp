#pragma once

#include <keel/sparse.h>
#include <keel/array.h>
#include <keel/ref.h>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <new>

namespace numkit {

enum class SparseKind : keel::u8 { Double = 0, Complex, Logical };

struct SparseData {
    bool isSingle = false;
    keel::usize nzmax = 0u;

    explicit SparseData(keel::sparse::SparseMatrix<keel::f64> mat,
                        keel::usize cap = 0u, bool single = false) noexcept
        : isSingle(single)
        , nzmax(cap)
        , kind_(SparseKind::Double)
        , d_(keel::move(mat))
    {}

    explicit SparseData(keel::sparse::SparseMatrix<keel::c64> mat,
                        keel::usize cap = 0u, bool single = false) noexcept
        : isSingle(single)
        , nzmax(cap)
        , kind_(SparseKind::Complex)
        , c_(keel::move(mat))
    {}

    explicit SparseData(keel::sparse::SparseMatrix<keel::u8> mat,
                        keel::usize cap = 0u) noexcept
        : isSingle(false)
        , nzmax(cap)
        , kind_(SparseKind::Logical)
        , l_(keel::move(mat))
    {}

    SparseData(const SparseData &) = delete;
    SparseData &operator=(const SparseData &) = delete;

    SparseData(SparseData &&o) noexcept
        : isSingle(o.isSingle)
        , nzmax(o.nzmax)
        , kind_(o.kind_)
    {
        switch (kind_) {
        case SparseKind::Double:  ::new (&d_) keel::sparse::SparseMatrix<keel::f64>(keel::move(o.d_)); break;
        case SparseKind::Complex: ::new (&c_) keel::sparse::SparseMatrix<keel::c64>(keel::move(o.c_)); break;
        case SparseKind::Logical: ::new (&l_) keel::sparse::SparseMatrix<keel::u8>(keel::move(o.l_));  break;
        }
    }

    SparseData &operator=(SparseData &&o) noexcept
    {
        if (this != &o) {
            destroyActive();
            isSingle = o.isSingle;
            nzmax = o.nzmax;
            kind_ = o.kind_;
            switch (kind_) {
            case SparseKind::Double:  ::new (&d_) keel::sparse::SparseMatrix<keel::f64>(keel::move(o.d_)); break;
            case SparseKind::Complex: ::new (&c_) keel::sparse::SparseMatrix<keel::c64>(keel::move(o.c_)); break;
            case SparseKind::Logical: ::new (&l_) keel::sparse::SparseMatrix<keel::u8>(keel::move(o.l_));  break;
            }
        }
        return *this;
    }

    ~SparseData() noexcept { destroyActive(); }

    [[nodiscard]] SparseKind kind() const noexcept { return kind_; }
    [[nodiscard]] bool isDouble() const noexcept { return kind_ == SparseKind::Double; }
    [[nodiscard]] bool isComplex() const noexcept { return kind_ == SparseKind::Complex; }
    [[nodiscard]] bool isLogical() const noexcept { return kind_ == SparseKind::Logical; }

    [[nodiscard]] keel::usize rows() const noexcept
    {
        switch (kind_) {
        case SparseKind::Double:  return d_.rows;
        case SparseKind::Complex: return c_.rows;
        case SparseKind::Logical: return l_.rows;
        }
        return 0u;
    }

    [[nodiscard]] keel::usize cols() const noexcept
    {
        switch (kind_) {
        case SparseKind::Double:  return d_.cols;
        case SparseKind::Complex: return c_.cols;
        case SparseKind::Logical: return l_.cols;
        }
        return 0u;
    }

    [[nodiscard]] keel::usize nnz() const noexcept
    {
        switch (kind_) {
        case SparseKind::Double:  return d_.nnz();
        case SparseKind::Complex: return c_.nnz();
        case SparseKind::Logical: return l_.nnz();
        }
        return 0u;
    }

    [[nodiscard]] const keel::sparse::SparseMatrix<keel::f64> &doubleMat() const noexcept { return d_; }
    [[nodiscard]] keel::sparse::SparseMatrix<keel::f64> &doubleMatMut() noexcept { return d_; }
    [[nodiscard]] const keel::sparse::SparseMatrix<keel::c64> &complexMat() const noexcept { return c_; }
    [[nodiscard]] keel::sparse::SparseMatrix<keel::c64> &complexMatMut() noexcept { return c_; }
    [[nodiscard]] const keel::sparse::SparseMatrix<keel::u8> &logicalMat() const noexcept { return l_; }
    [[nodiscard]] keel::sparse::SparseMatrix<keel::u8> &logicalMatMut() noexcept { return l_; }

private:
    void destroyActive() noexcept
    {
        switch (kind_) {
        case SparseKind::Double:  d_.~SparseMatrix(); break;
        case SparseKind::Complex: c_.~SparseMatrix(); break;
        case SparseKind::Logical: l_.~SparseMatrix(); break;
        }
    }

    SparseKind kind_ = SparseKind::Double;
    union {
        keel::sparse::SparseMatrix<keel::f64> d_;
        keel::sparse::SparseMatrix<keel::c64> c_;
        keel::sparse::SparseMatrix<keel::u8> l_;
    };
};

struct SparseValueAccess {
    [[nodiscard]] static SparseData *mutableData(Value &v);
    [[nodiscard]] static const SparseData *constData(const Value &v);

    [[nodiscard]] static Value makeDouble(keel::sparse::SparseMatrix<keel::f64> mat,
                                          keel::usize nzmax = 0,
                                          keel::Allocator *alloc = nullptr);
    [[nodiscard]] static Value makeComplex(keel::sparse::SparseMatrix<keel::c64> mat,
                                           keel::usize nzmax = 0,
                                           keel::Allocator *alloc = nullptr);
    [[nodiscard]] static Value makeLogical(keel::sparse::SparseMatrix<keel::u8> mat,
                                           keel::usize nzmax = 0,
                                           keel::Allocator *alloc = nullptr);

    [[nodiscard]] static keel::sparse::SparseMatrix<keel::f64> asDouble(const Value &v,
                                                                        keel::Allocator *alloc = nullptr);
    [[nodiscard]] static keel::sparse::SparseMatrix<keel::c64> asComplex(const Value &v,
                                                                         keel::Allocator *alloc = nullptr);
    [[nodiscard]] static keel::sparse::SparseMatrix<keel::u8> asLogical(const Value &v,
                                                                        keel::Allocator *alloc = nullptr);

    [[nodiscard]] static Value toFull(const Value &v, keel::Allocator *alloc = nullptr);
    [[nodiscard]] static Value toSingle(const Value &v, keel::Allocator *alloc = nullptr);
    [[nodiscard]] static Value toDouble(const Value &v, keel::Allocator *alloc = nullptr);
    [[nodiscard]] static Value toLogical(const Value &v, keel::Allocator *alloc = nullptr);
    [[nodiscard]] static Value fromDense(const Value &v, keel::Allocator *alloc = nullptr);
    [[nodiscard]] static keel::f64 elemDouble(const Value &v, keel::usize row, keel::usize col);
    [[nodiscard]] static keel::c64 elemComplex(const Value &v, keel::usize row, keel::usize col);
    [[nodiscard]] static Value buildFromTripletArrays(keel::usize outM, keel::usize outN,
                                                      bool isLogical, bool isComplex,
                                                      const keel::Array<keel::i64> &ri,
                                                      const keel::Array<keel::i64> &ci,
                                                      const keel::Array<keel::c64> &cv,
                                                      keel::Allocator *alloc = nullptr);
    static void appendSparseTriplets(const Value &v, keel::Array<keel::i64> &rows,
                                     keel::Array<keel::i64> &cols, keel::Array<keel::c64> &vals,
                                     keel::usize colOffset, keel::usize rowOffset,
                                     bool &outHasComplex);

    template <typename T>
    [[nodiscard]] static keel::sparse::SparseMatrix<T> unwrap(
        keel::Result<keel::sparse::SparseMatrix<T>> res, keel::StringRef fn = "sparse")
    {
        if (!res.is_ok())
            throw Error("Sparse operation failed.", 0, 0, fn, "", "numkit:sparse:failed");
        return keel::move(*res);
    }

    template <typename T>
    [[nodiscard]] static keel::sparse::SparseMatrix<T> triplets(
        keel::usize m, keel::usize n,
        keel::ArrayRef<keel::i64> r, keel::ArrayRef<keel::i64> c, keel::ArrayRef<T> v,
        keel::Allocator *a = nullptr, keel::StringRef fn = "sparse")
    {
        return unwrap(keel::sparse::from_triplets<T>(m, n, r, c, v, true, a), fn);
    }
};

// ── Value-layer sparse hooks ─────────────────────────────────────────────────

[[nodiscard]] bool sparseValuesEqual(const Value &a, const Value &b, bool nanEqual);
[[nodiscard]] Value sparseIndexGet1D(const Value &v, const keel::usize *indices, keel::usize count,
                                     const Dims &shape, keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseIndexGet2D(const Value &v, const keel::usize *rowIdx, keel::usize nrows,
                                     const keel::usize *colIdx, keel::usize ncols,
                                     keel::Allocator *alloc = nullptr);
void sparseIndexSet1D(Value &v, const keel::usize *indices, keel::usize count, const Value &rhs,
                      keel::Allocator *alloc = nullptr);
void sparseIndexSet2D(Value &v, const keel::usize *rowIdx, keel::usize nrows,
                      const keel::usize *colIdx, keel::usize ncols, const Value &rhs,
                      keel::Allocator *alloc = nullptr);
void sparseCopyAsDouble(const Value &v, keel::f64 *dst);
void sparseCopyAsComplex(const Value &v, keel::c64 *dst);
void sparseCopyAsLogicalBytes(const Value &v, keel::u8 *dst, keel::usize maxCount);
[[nodiscard]] Value sparseConcat(const Value *elems, keel::usize count, keel::usize dim,
                                 keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseTranspose(const Value &v, bool conjugate,
                                    keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseReshape(const Value &v, keel::usize rows, keel::usize cols,
                                  keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseFlip(const Value &v, keel::i32 axis,
                               keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseRot90(const Value &v, keel::i32 kMod,
                                keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseRepmat(const Value &v, keel::ArrayRef<keel::usize> tiles,
                                 keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseCircshift(const Value &v, keel::i64 kRow, keel::i64 kCol,
                                    keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseRepelem(const Value &v,
                                  keel::ArrayRef<keel::usize> rowMap,
                                  keel::ArrayRef<keel::usize> colMap,
                                  keel::Allocator *alloc = nullptr);
void sparseFormatDisplay(const Value &v, keel::String &os);
void sparseFind(const Value &v, keel::usize k, bool findLast,
                Value &outI, Value &outJ, Value &outV, keel::usize nargout,
                keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::usize sparseCountNnz(const Value &v);
[[nodiscard]] Value sparseNonzeros(const Value &v, keel::Allocator *alloc = nullptr);

enum class SparseFloatPred : keel::u8 {
    ISNAN,
    ISINF,
    ISFINITE
};

[[nodiscard]] Value sparseFloatPredicate(const Value &v, SparseFloatPred kind,
                                         keel::Allocator *alloc = nullptr);

// ── Math-layer sparse hooks ──────────────────────────────────────────────────

[[nodiscard]] Value sparseBuildFromArgs(const Value *args, keel::usize nArgs,
                                        keel::Allocator *alloc = nullptr);
void sparseSpdiags(const Value *args, keel::usize nArgs, Value *outs, keel::usize nOuts,
                   keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseIchol(const Value &A, const Value &opts,
                                keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseEye(keel::usize m, keel::usize n, keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseOnesPattern(const Value &v, keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseAlloc(keel::usize m, keel::usize n, keel::usize nzmax,
                                keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseFromPatternAndValues(const Value &pattern, const Value &nzVals,
                                               keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseAccumarray(const Value &subs, const Value &val,
                                     keel::usize outRows, keel::usize outCols,
                                     keel::f64 fillVal, bool useMean,
                                     keel::Allocator *alloc = nullptr);

enum class SparseUnaryOp : keel::u8 {
    UMINUS,
    UPLUS,
    ABS,
    REAL,
    IMAG,
    CONJ,
    SQRT,
    SIN,
    COS,
    TAN,
    EXP,
    LOG,
    LOG10,
    SIGN,
    FLOOR,
    CEIL,
    ROUND,
    FIX,
    NOT
};

enum class SparseBinaryOp : keel::u8 {
    PLUS,
    MINUS,
    TIMES,
    RDIVIDE,
    LDIVIDE,
    POWER,
    EQ,
    NE,
    LT,
    LE,
    GT,
    GE,
    AND,
    OR,
    XOR
};

[[nodiscard]] Value sparseUnary(const Value &v, SparseUnaryOp op,
                                keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseBinary(const Value &a, const Value &b, SparseBinaryOp op,
                                 keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseSum(const Value &v, keel::i64 dim,
                              keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseProd(const Value &v, keel::i64 dim,
                               keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseMean(const Value &v, keel::i64 dim,
                               keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseSumOpts(const Value &v, const Value *opts, keel::usize nOpts,
                                  keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseProdOpts(const Value &v, const Value *opts, keel::usize nOpts,
                                   keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseMeanOpts(const Value &v, const Value *opts, keel::usize nOpts,
                                   keel::Allocator *alloc = nullptr);
void sparseMinMax(const Value &v, keel::i64 dim, bool isMax, bool omitNan,
                  keel::u8 cmpMode, keel::MutArrayRef<Value> outs,
                  keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseAnyAll(const Value &v, keel::i64 dim, bool isAny,
                                 keel::Allocator *alloc = nullptr);

// ── Linalg-layer sparse hooks ────────────────────────────────────────────────

[[nodiscard]] Value sparseMtimes(const Value &a, const Value &b,
                                 keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseMldivide(const Value &a, const Value &b,
                                   keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseMrdivide(const Value &a, const Value &b,
                                   keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseChol(const Value &a, bool lower, keel::usize &outFailPos,
                               keel::Allocator *alloc = nullptr);
void sparseCholOrd(const Value &a, bool lower, bool vectorPerm,
                   keel::usize &outFailPos, Value &outR, Value &outP,
                   keel::Allocator *alloc = nullptr);
void sparseLu(const Value &a, keel::usize nargout,
              Value &outL, Value &outU, Value &outP, Value &outQ,
              bool vectorPerm, keel::Allocator *alloc = nullptr,
              Value *outD = nullptr);
[[nodiscard]] Value sparseConvertFromDense(const Value &d, keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseAmd(const Value &a, const Value &opts, keel::Allocator *alloc = nullptr);
void sparseSymamd(const Value &a, const Value &knobs, keel::MutArrayRef<Value> outs,
                  keel::Allocator *alloc = nullptr);
void sparseColamd(const Value &a, const Value &knobs, keel::MutArrayRef<Value> outs,
                  keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseSprank(const Value &a, keel::Allocator *alloc = nullptr);
void sparseDmperm(const Value &a, keel::MutArrayRef<Value> outs,
                  keel::Allocator *alloc = nullptr);
void sparseEtree(const Value &a, const Value &mode, keel::MutArrayRef<Value> outs,
                 keel::Allocator *alloc = nullptr);
void sparseSymbfact(const Value &a, const Value &kind, const Value &mode,
                    keel::MutArrayRef<Value> outs, keel::Allocator *alloc = nullptr);
void sparseIlu(const Value &a, const Value &opts, keel::MutArrayRef<Value> outs,
               keel::Allocator *alloc = nullptr);
void sparseQr(const Value &a, keel::usize nargout,
              Value &outQ, Value &outR, Value &outE,
              bool vectorPerm, bool econ = false, keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseKron(const Value &a, const Value &b,
                               keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseTril(const Value &a, keel::i64 k,
                               keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseTriu(const Value &a, keel::i64 k,
                               keel::Allocator *alloc = nullptr);
[[nodiscard]] Value sparseDiag(const Value &a, keel::i64 k,
                               keel::Allocator *alloc = nullptr);
[[nodiscard]] keel::f64 sparseNorm(const Value &a, const Value &pArg);
[[nodiscard]] bool sparseIsSymmetric(const Value &a, bool skew = false);
[[nodiscard]] bool sparseIsHermitian(const Value &a, bool skew = false);
[[nodiscard]] bool sparseIsTril(const Value &a);
[[nodiscard]] bool sparseIsTriu(const Value &a);
[[nodiscard]] bool sparseIsDiag(const Value &a);

[[nodiscard]] keel::usize sparseNnz(const Value &v);
[[nodiscard]] keel::usize sparseNzmax(const Value &v);
[[nodiscard]] Value toFull(const Value &v, keel::Allocator *alloc = nullptr);

} // namespace numkit
