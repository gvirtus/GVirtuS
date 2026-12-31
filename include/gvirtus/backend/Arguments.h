#pragma once

#include <gvirtus/backend/Handler.h>
#include <gvirtus/common/Wire.h>
#include <gvirtus/communicators/Buffer.h>
#include <gvirtus/communicators/Result.h>

#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace gvirtus::backend {

/** Decodes the arguments encoded by gvirtus::frontend::Call, in the same order. */
class Arguments {
 public:
  explicit Arguments(communicators::Buffer &input)
      : mInput(input), mOutput(std::make_shared<communicators::Buffer>()) {
    // Results are produced in place, so the buffer must not move afterwards.
    const auto results = mInput.Get<std::uint64_t>();
    if (results > communicators::Buffer::kLimit) throw std::string("malformed request: size of the results");
    mOutput->Reserve(results + kTailReserve);
    mCapacity = results;
  }

  template <class T>
  T Value() {
    typename std::remove_cv<T>::type value;
    memcpy(&value, mInput.ConsumeAligned(sizeof(T)), sizeof(T));
    return value;
  }

  /** Usable for any pointer parameter, whatever its constness. */
  template <class T>
  T Pointer() {
    return reinterpret_cast<T>(reinterpret_cast<std::uintptr_t>(Address()));
  }

  /** Aligned bytes written with frontend::Call::Bytes(). */
  char *Bytes(size_t size) { return mInput.ConsumeAligned(size); }

  /** Address and size of an input, for routines that keep a copy. */
  const char *Content(size_t &size) {
    if (Value<common::PointerTag>() != common::PointerTag::In) throw std::string("content expected");
    size = Value<std::uint64_t>();
    return mInput.ConsumeAligned(size);
  }

  /** Space for a result whose size the client was told before: it must agree. */
  char *Space(size_t size) {
    if (Value<common::PointerTag>() != common::PointerTag::Out || Value<std::uint64_t>() != size)
      throw std::string("result of another size expected");
    return Output(size);
  }

  std::shared_ptr<communicators::Result> Finish(int code) {
    CopyBack();
    return std::make_shared<communicators::Result>(code, mOutput);
  }

  template <class T>
  std::shared_ptr<communicators::Result> FinishValue(const T &value) {
    CopyBack();
    memcpy(mOutput->AppendAligned(sizeof(T)), &value, sizeof(T));
    return std::make_shared<communicators::Result>(0, mOutput);
  }

  std::shared_ptr<communicators::Result> FinishString(const char *text) {
    CopyBack();
    AppendText(text);
    return std::make_shared<communicators::Result>(0, mOutput);
  }

 private:
  static constexpr size_t kTailReserve = 256;
  struct Returned {
    char *destination;
    const char *source;
    size_t size;
  };

  void *Address() {
    switch (Value<common::PointerTag>()) {
      case common::PointerTag::Null:
        return nullptr;
      case common::PointerTag::Opaque:
        return reinterpret_cast<void *>(static_cast<std::uintptr_t>(Value<std::uint64_t>()));
      case common::PointerTag::In: {
        const auto size = Value<std::uint64_t>();
        return mInput.ConsumeAligned(size);
      }
      case common::PointerTag::InOut: {
        const auto size = Value<std::uint64_t>();
        char *content = mInput.ConsumeAligned(size);
        mReturned.push_back({Output(size), content, size});
        return content;
      }
      case common::PointerTag::Out: {
        const auto size = Value<std::uint64_t>();
        char *content = Output(size);
        // Small results may be left untouched by a failing call: do not leak
        // backend memory in that case. Bulk data is always overwritten or
        // reported as an error.
        if (size <= 64 * 1024) memset(content, 0, size);
        return content;
      }
      case common::PointerTag::Scratch: {
        const auto size = Value<std::uint64_t>();
        if (size > communicators::Buffer::kLimit) throw std::string("malformed request: size of a work area");
        mScratch.push_back(std::make_unique<std::uint64_t[]>(size / 8 + 1));
        return mScratch.back().get();
      }
      case common::PointerTag::OutString: {
        mStrings.push_back(std::make_unique<Text>(Text{nullptr}));
        return &mStrings.back()->value;
      }
      case common::PointerTag::Strings: {
        const auto count = Value<std::uint64_t>();
        mArrays.push_back(std::make_unique<std::vector<const char *>>());
        for (std::uint64_t i = 0; i < count; i++) {
          const auto size = Value<std::uint64_t>();
          mArrays.back()->push_back(mInput.ConsumeAligned(size));
        }
        mArrays.back()->push_back(nullptr);
        return mArrays.back()->data();
      }
    }
    throw std::string("malformed pointer argument");
  }

  char *Output(size_t size) {
    if (mCapacity < 16 || size > mCapacity - 16)
      throw std::string("malformed request: results exceed the announced size");
    mCapacity -= size + 16;
    return mOutput->AppendAligned(size);
  }

  void AppendText(const char *text) {
    const std::uint64_t size = text == nullptr ? 0 : strlen(text) + 1;
    memcpy(mOutput->AppendAligned(sizeof(size)), &size, sizeof(size));
    if (size > 0) memcpy(mOutput->AppendAligned(size), text, size);
  }

  void CopyBack() {
    for (const Returned &r : mReturned) memcpy(r.destination, r.source, r.size);
    // Texts follow the fixed-size results, whatever their place in the signature.
    for (const auto &text : mStrings) AppendText(text->value);
  }

  communicators::Buffer &mInput;
  std::shared_ptr<communicators::Buffer> mOutput;
  std::uint64_t mCapacity = 0;
  std::vector<Returned> mReturned;
  struct Text {
    const char *value;
  };
  std::vector<std::unique_ptr<Text>> mStrings;
  std::vector<std::unique_ptr<std::uint64_t[]>> mScratch;
  std::vector<std::unique_ptr<std::vector<const char *>>> mArrays;
};

/** Handler backed by a table of generated (and a few hand-written) routines. */
class TableHandler : public Handler {
 public:
  using Routine = std::shared_ptr<communicators::Result> (*)(communicators::Buffer &);
  using Table = std::unordered_map<std::string, Routine>;

  explicit TableHandler(Table table) : mTable(std::move(table)) {}
  bool CanExecute(std::string routine) override { return mTable.count(routine) != 0; }
  std::shared_ptr<communicators::Result> Execute(
      std::string routine, std::shared_ptr<communicators::Buffer> input) override {
    return mTable.at(routine)(*input);
  }

 private:
  const Table mTable;  // immutable, hence safe for the threads of a session
};
}  // namespace gvirtus::backend
