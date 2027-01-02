/**
 * What the client keeps for each thread of the program, and the threads of its own.
 *
 * A program may call CUDA while a thread ends: in the destructors of its thread_local objects, and in those of
 * pthread_key_create(). The objects of the client must still exist then, and after exit() too, when the functions given
 * to atexit() run. So they are not thread_local objects with a destructor: use ThreadOwned().
 */
#pragma once

#include <functional>
#include <thread>

namespace gvirtus::frontend {
/** Calls function(argument) when this thread ends, after the destructors of the program. Never in the first thread. */
void AtThreadEnd(void (*function)(void *), void *argument);

template <class Tag, class T>
T *&ThreadSlotOf() {
  static thread_local T *object = nullptr;  // without a destructor: valid until the thread has gone
  return object;
}

/** The object of this thread for `Tag`, a type of the caller, made at the first use. */
template <class Tag, class T>
T &ThreadOwned() {
  T *&object = ThreadSlotOf<Tag, T>();
  if (object == nullptr) {
    object = new T();
    AtThreadEnd(
        [](void *mine) {
          // Asked again, because macOS may have replaced the thread_local variables in the meantime.
          T *&now = ThreadSlotOf<Tag, T>();
          if (now == mine) now = nullptr;
          delete static_cast<T *>(mine);
        },
        object);
  }
  return *object;
}

/**
 * A thread of the client. It takes no signals, which are for the threads of the program, and may use all the
 * processors of the process: OpenMP and others bind the thread that starts this one to a single core.
 */
std::thread HelperThread(std::function<void()> run);
/** The same, for one that never ends. */
void StartHelperThread(std::function<void()> run);

/** Processors that this process could use when it began, before any of its threads was bound. */
unsigned Processors();
/** To be called before a thread changes its processors. */
void RememberProcessors();

/**
 * While it exists, pthread_cancel() waits. A thread that disappeared in the middle of a message would take with it the
 * connection, and a request that others must follow. The real libraries have no such points either.
 */
class NotCancelled {
 public:
  NotCancelled();
  ~NotCancelled();
  NotCancelled(const NotCancelled &) = delete;
  NotCancelled &operator=(const NotCancelled &) = delete;

 private:
  int mPrevious;
};
}  // namespace gvirtus::frontend
