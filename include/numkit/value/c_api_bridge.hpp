// include/numkit/value/c_api_bridge.hpp
//
// C++ bridge between `numkit::Value` and `numkit_val*` handles.
// Allocation (`boxValue`) and deallocation (`numkit_val_release`) always execute
// inside `numkit_value_c` so CRT heaps and handle counters stay unified across
// all shared libraries on Windows, Linux, and macOS.
#pragma once

#include <numkit/value/c_api.h>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/small_array.h>
#include <keel/array.h>

#include <exception>

namespace numkit::c_abi {

NUMKIT_VALUE_API numkit_val *boxValue(Value v);
NUMKIT_VALUE_API const Value &unboxValue(const numkit_val *v);
NUMKIT_VALUE_API Value &unboxValueMut(numkit_val *v);

inline void clearError(numkit_error *err) noexcept
{
    if (err) {
        err->code = 0;
        err->message[0] = '\0';
    }
}

inline void setError(numkit_error *err, keel::i32 code, const char *msg) noexcept
{
    if (!err) return;
    err->code = code == 0 ? 1 : code;
    if (!msg) {
        err->message[0] = '\0';
        return;
    }
    const keel::StringRef sr(msg);
    const keel::usize n = keel::min<keel::usize>(sr.size(), sizeof(err->message) - 1);
    if (n > 0)
        keel::mem_copy(err->message, sr.data(), n);
    err->message[n] = '\0';
}

inline void invokeHostCallback(numkit_host_fn fn,
                               void *userData,
                               keel::ArrayRef<Value> args,
                               keel::usize nargout,
                               keel::MutArrayRef<Value> outs)
{
    keel::SmallArray<numkit_val *, 16> boxedArgs;
    boxedArgs.reserve(args.size());
    for (keel::usize i = 0; i < args.size(); ++i) {
        boxedArgs.push_back(boxValue(args[i]));
    }

    const keel::usize actualOut = outs.empty() ? 1 : outs.size();
    keel::SmallArray<numkit_val *, 16> rawOuts;
    rawOuts.assign(actualOut, nullptr);
    numkit_error cbErr{};
    clearError(&cbErr);

    const keel::i32 rc = fn(userData,
                boxedArgs.empty() ? nullptr : boxedArgs.data(),
                boxedArgs.size(),
                nargout,
                rawOuts.data(),
                &cbErr);

    for (numkit_val *p : boxedArgs) {
        numkit_val_release(p);
    }

    if (rc != 0) {
        for (numkit_val *p : rawOuts) {
            numkit_val_release(p);
        }
        throw numkit::Error(cbErr.message[0] ? cbErr.message : "Host callback failed");
    }

    for (keel::usize i = 0; i < rawOuts.size(); ++i) {
        if (rawOuts[i]) {
            if (i < outs.size()) {
                outs[i] = keel::move(unboxValueMut(rawOuts[i]));
            }
            numkit_val_release(rawOuts[i]);
        }
    }
}

template <typename Ctx>
inline void hostCallbackTrampoline(void (*fnPtr)(),
                                   void *userData,
                                   keel::ArrayRef<Value> args,
                                   keel::usize nargout,
                                   keel::MutArrayRef<Value> outs,
                                   Ctx & /*ctx*/)
{
    invokeHostCallback(reinterpret_cast<numkit_host_fn>(fnPtr), userData, args, nargout, outs);
}

template <typename InvokeFn>
inline keel::i32 runDispatch(const numkit_val *const *args,
                             keel::usize nargs,
                             keel::usize nargout,
                             numkit_val **outs,
                             numkit_error *err,
                             const char *domainName,
                             InvokeFn &&doInvoke) noexcept
{
    clearError(err);
    try {
        if (nargout > 0u && !outs) {
            setError(err, 1, "outs array must be non-null when nargout > 0");
            return 1;
        }
        for (keel::usize i = 0u; i < nargout; ++i) {
            outs[i] = nullptr;
        }

        Value inStack[8];
        keel::Array<Value> inHeap;
        Value *inPtr = inStack;
        if (nargs > 8u) {
            inHeap.resize(nargs);
            inPtr = inHeap.data();
        }
        for (keel::usize i = 0u; i < nargs; ++i) {
            inPtr[i] = (args && args[i]) ? unboxValue(args[i]) : Value::Empty;
        }

        const keel::usize outSlots = (nargout == 0u) ? 1u : nargout;
        Value outStack[4];
        keel::Array<Value> outHeap;
        Value *outPtr = outStack;
        if (outSlots > 4u) {
            outHeap.resize(outSlots);
            outPtr = outHeap.data();
        }

        doInvoke(keel::ArrayRef<Value>(inPtr, nargs), nargout,
                 keel::MutArrayRef<Value>(outPtr, outSlots));

        keel::usize boxed = 0u;
        try {
            for (; boxed < nargout; ++boxed) {
                outs[boxed] = boxValue(keel::move(outPtr[boxed]));
            }
        } catch (...) {
            for (keel::usize j = 0u; j < boxed; ++j) {
                numkit_val_release(outs[j]);
                outs[j] = nullptr;
            }
            throw;
        }
        return 0;
    } catch (const keel::Exception &ex) {
        setError(err, 1, ex.what());
        return 1;
    } catch (...) {
        setError(err, 1, domainName ? domainName : "Unknown C++ exception in numkit");
        return 1;
    }
}

} // namespace numkit::c_abi
