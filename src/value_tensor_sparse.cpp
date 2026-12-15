#include <numkit/value/tensor_ops.hpp>
#include <numkit/value/sparse_ops.hpp>

namespace numkit {

Value sparse(keel::ArrayRef<Value> args, keel::Allocator *mr)
{
    return sparseBuildFromArgs(args.data(), args.size(), mr);
}

Value full(const Value &x, keel::Allocator *mr)
{
    return toFull(x, mr);
}

void spdiags(keel::ArrayRef<Value> args, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    sparseSpdiags(args.data(), args.size(), outs.data(), outs.size(), mr);
}

Value ichol(const Value &A, const Value &opts, keel::Allocator *mr)
{
    return sparseIchol(A, opts, mr);
}

} // namespace numkit
