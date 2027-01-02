/*
 * gVirtuS -- A GPGPU transparent virtualization component.
 *
 * Copyright (C) 2009-2010  The University of Napoli Parthenope at Naples.
 *
 * This file is part of gVirtuS.
 *
 * gVirtuS is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * gVirtuS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with gVirtuS; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA
 *
 * Written by: Giuseppe Coviello <giuseppe.coviello@uniparthenope.it>,
 *             Department of Applied Science
 */

/**
 * @file   Frontend.h
 * @author Giuseppe Coviello <giuseppe.coviello@uniparthenope.it>
 * @date   Wed Sep 30 12:57:11 2009
 *
 * @brief
 *
 *
 */

#pragma once

#include <pthread.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <gvirtus/common/LD_Lib.h>
#include <gvirtus/communicators/Buffer.h>
#include <gvirtus/communicators/Communicator.h>


namespace gvirtus::frontend {
/**
 * Frontend is the object used by every cuda routine wrapper for requesting the
 * execution to the backend.
 *
 * Frontend is a singleton, the single instance can be retrived through the
 * static member getInstance().
 *
 * For requesting the execution of a cuda routine to the backend the wrapper has
 * to:
 * -# retrieve the Frontend instance.
 * -# prepare the execution using the Prepare() method.
 * -# add the input parameters in the correct order with the Add...() methods.
 * -# requests the execution of a named routine with Execute() method.
 * -# check if the execution has been executed successfully with Success().
 * -# retrieve the output parameters with the Get...() methods.
 *
 * Note that every pointer is assumed to be an output parameter. Every output
 * parameter must be retrieved otherwise the Frontend will be left in a dirty
 * status.
 */
class Frontend {
 public:
  virtual ~Frontend();

  /**
   * Retrieves the instance of the Frontend class of this thread, for the current server: see Servers.h.
   *
   * @param register_var
   *
   * @return The instance of the Frontend class.
   */
  static Frontend *GetFrontend(communicators::Communicator *c = NULL);

  /**
   * Requests the execution of the CUDA RunTime routine with the arguments
   * marshalled in the input_buffer.
   * input_buffer is an optional parameter: if it isn't provided any then
   * frontend will use the internal one.
   *
   * @param routine the name of the routine to execute.
   * @param input_buffer the buffer containing the parameters of the routine.
   */
  void Execute(const char *routine,
               const communicators::Buffer *input_buffer = NULL);

  /**
   * Prepares the Frontend for the execution. This method _must_ be called
   * before any requests of execution or any method for adding parameters for
   * the next execution.
   */
  void Prepare();

  inline communicators::Buffer *GetInputBuffer() { return mpInputBuffer.get(); }

  inline communicators::Buffer *GetOutputBuffer() {
    return mpOutputBuffer.get();
  }

  inline communicators::Buffer *GetLaunchBuffer() {
    return mpLaunchBuffer.get();
  }

  /**
   * Returns the exit code of the last execution request.
   *
   * @return the exit code of the last execution request.
   */
  int GetExitCode() { return mExitCode; }
  void SetExitCode(int code) { mExitCode = code; }

  /** Bytes sent from the caller's memory, inserted at an offset of the buffer. */
  struct External {
    size_t offset;
    const void *data;
    size_t size;
  };
  /**
   * Sends a request without copying the external parts. With one_way there is no
   * reply; otherwise ReceiveHeader() must follow, then the payload is read either
   * with ReceivePayload() or piecewise from Stream(). False on failure.
   * `content`: the end of the request, written by a function while it becomes available.
   */
  struct Content {
    size_t size;
    std::function<void(communicators::Communicator &)> write;
  };
  bool Send(const char *routine, const communicators::Buffer &input,
            const std::vector<External> &externals, bool one_way, const Content *content = nullptr);
  bool ReceiveHeader(const char *routine, size_t &payload);
  bool ReceivePayload(const char *routine, size_t payload);
  communicators::Communicator *Stream();
  /** Marks the connection as unusable after a failure in the middle of a message. */
  void Fail(const char *routine, const std::string &reason);
  /**
   * After a one-way request that the server may not have: closes this connection, and tells the session, where the
   * later requests of other threads would otherwise wait for ever.
   */
  void Lost();
  /** First error of the one-way requests since the last call to this method. */
  int TakeDeferredError();

  /** Device selected by this thread, or -1 when not known. */
  static int &CurrentDevice();
  /**
   * Set by the thread that serves callbacks: its requests must not wait for work
   * which may itself be waiting for a callback.
   */
  static bool &Unordered();

  /** Grows with each request that may give work to the device. Never 0. */
  static unsigned long Activity();
  /** Context selected by this thread, or UnknownContext(). */
  static void *&CurrentContext();
  static void *UnknownContext() { return reinterpret_cast<void *>(~std::uintptr_t{0}); }
  /** The contexts under the current one, as far as this thread knows them: what each push has covered. */
  struct Covered {
    static constexpr int kMost = 8;
    void *contexts[kMost];
    int count;
  };
  static Covered &CoveredContexts();
  /** After a call that may change the current context. */
  static void ForgetCurrent() {
    CurrentDevice() = -1;
    CurrentContext() = UnknownContext();
    CoveredContexts().count = 0;
  }

  /** Logs a warning through the frontend logger (stderr). */
  static void Warn(const std::string &message);
  /** Content that did not travel in a request, for the statistics. */
  static void Count(size_t bytes, double seconds, bool sent);

  inline bool initialized() { return mpInitialized; }  // should be commented

  /**
   * Checks if the latest execution had been completed successfully.
   *
   * @return True if the last execution had been completed successfully.
   */
  bool Success(int success_value = 0) { return mExitCode == success_value; }


 private:
  /**
   * Constructs a new Frontend. It creates and sets also the Communicator to
   * use obtaining the information from the configuration file which path is
   * setted at compile time.
   */
  void Init(communicators::Communicator *c);
  static Frontend *New(int server);
  std::shared_ptr<common::LD_Lib<communicators::Communicator,
                                 std::shared_ptr<communicators::Endpoint>>>
      _communicator;
  std::shared_ptr<communicators::Communicator> mStream;  // the same, or its protected form
  std::shared_ptr<communicators::Buffer> mpInputBuffer;
  std::shared_ptr<communicators::Buffer> mpOutputBuffer;
  std::shared_ptr<communicators::Buffer> mpLaunchBuffer;

  int mServer = 0;
  int mExitCode = -1;
  int mDeferred = 0;
  bool mpInitialized = false;
};
}  // namespace gvirtus::frontend
