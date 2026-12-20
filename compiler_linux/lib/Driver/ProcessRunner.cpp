// Driver/ProcessRunner.cpp (Linux / POSIX overlay)
//
// Launches child processes directly with fork + execve (no shell), captures
// stdout and stderr through independent pipes, and waits for termination.
// PATH lookup and relative-program resolution happen in the parent before the
// fork, so the child only calls async-signal-safe primitives before execve.

#include "nirqoba/Driver/ProcessRunner.h"

#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace nirq {
using namespace std;
namespace {

bool set_cloexec(int fd, bool on) {
  const int flags = ::fcntl(fd, F_GETFD);
  if (flags < 0) return false;
  const int updated = on ? (flags | FD_CLOEXEC) : (flags & ~FD_CLOEXEC);
  return ::fcntl(fd, F_SETFD, updated) == 0;
}

bool set_nonblocking(int fd) {
  const int flags = ::fcntl(fd, F_GETFL);
  if (flags < 0) return false;
  return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

bool make_pipe(int fds[2], bool cloexec_both) {
  int raw[2] = {-1, -1};
#if defined(__linux__)
  if (::pipe2(raw, O_CLOEXEC) != 0) return false;
#else
  if (::pipe(raw) != 0) return false;
  if (!set_cloexec(raw[0], true) || !set_cloexec(raw[1], true)) {
    ::close(raw[0]);
    ::close(raw[1]);
    return false;
  }
#endif
  if (!cloexec_both) {
    // The write end must survive dup2 into the child's stdout/stderr; it is
    // closed explicitly in the child after dup2. Keep read ends close-on-exec.
    if (!set_cloexec(raw[1], false)) {
      ::close(raw[0]);
      ::close(raw[1]);
      return false;
    }
  }
  fds[0] = raw[0];
  fds[1] = raw[1];
  return true;
}

bool executable_file(const string& path) {
  struct stat info {};
  if (::stat(path.c_str(), &info) != 0) return false;
  if (!S_ISREG(info.st_mode)) return false;
  return ::access(path.c_str(), X_OK) == 0;
}

// Resolves the executable before fork: paths with a separator stay as given;
// a name that is an executable sibling in the current directory is run as
// "./name"; otherwise PATH is searched like execvp.
string resolve_executable(const string& executable) {
  if (executable.find('/') != string::npos) return executable;
  if (executable_file(executable)) return "./" + executable;
  const char* path_env = ::getenv("PATH");
  if (path_env == nullptr) return executable;
  string path(path_env);
  size_t start = 0;
  while (true) {
    const size_t colon = path.find(':', start);
    string dir = colon == string::npos ? path.substr(start)
                                       : path.substr(start, colon - start);
    if (dir.empty()) dir = ".";
    string candidate =
        dir.back() == '/' ? dir + executable : dir + "/" + executable;
    if (executable_file(candidate)) return candidate;
    if (colon == string::npos) break;
    start = colon + 1;
  }
  return executable;
}

void write_all_async_safe(int fd, const void* data, size_t size) {
  const char* bytes = static_cast<const char*>(data);
  while (size > 0) {
    const ssize_t written = ::write(fd, bytes, size);
    if (written > 0) {
      bytes += written;
      size -= static_cast<size_t>(written);
    } else if (written < 0 && errno == EINTR) {
      continue;
    } else {
      break;
    }
  }
}

void drain_pipes(int stdout_fd, int stderr_fd, string& out, string& err) {
  int fds[2] = {stdout_fd, stderr_fd};
  string* sinks[2] = {&out, &err};
  bool open[2] = {true, true};
  set_nonblocking(fds[0]);
  set_nonblocking(fds[1]);

  while (open[0] || open[1]) {
    struct pollfd poll_fds[2] = {};
    int indices[2] = {-1, -1};
    nfds_t count = 0;
    for (int i = 0; i < 2; ++i) {
      if (!open[i]) continue;
      poll_fds[count].fd = fds[i];
      poll_fds[count].events = POLLIN;
      indices[count] = i;
      ++count;
    }
    const int ready = ::poll(poll_fds, count, -1);
    if (ready < 0) {
      if (errno == EINTR) continue;
      break;
    }
    for (nfds_t p = 0; p < count; ++p) {
      if (poll_fds[p].revents == 0) continue;
      const int i = indices[p];
      char buffer[8192];
      while (open[i]) {
        const ssize_t n = ::read(fds[i], buffer, sizeof(buffer));
        if (n > 0) {
          sinks[i]->append(buffer, static_cast<size_t>(n));
          continue;
        }
        if (n == 0) {
          open[i] = false;
          ::close(fds[i]);
          break;
        }
        if (errno == EINTR) continue;
        // EAGAIN/EWOULDBLOCK: no more bytes queued; wait for the next poll.
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        open[i] = false;
        ::close(fds[i]);
        break;
      }
    }
  }
  for (int i = 0; i < 2; ++i) {
    if (open[i]) ::close(fds[i]);
  }
}

}  // namespace

ProcessResult run_process(const string& executable,
                          const vector<string>& arguments) {
  ProcessResult result;

  const string resolved = resolve_executable(executable);

  int stdout_pipe[2] = {-1, -1};
  int stderr_pipe[2] = {-1, -1};
  int error_pipe[2] = {-1, -1};
  if (!make_pipe(stdout_pipe, false)) {
    result.output = "Failed to create pipe for child process output: " +
                    string(strerror(errno));
    return result;
  }
  if (!make_pipe(stderr_pipe, false)) {
    const int saved = errno;
    ::close(stdout_pipe[0]);
    ::close(stdout_pipe[1]);
    result.output = "Failed to create pipe for child process error output: " +
                    string(strerror(saved));
    return result;
  }
  // The error-report pipe keeps FD_CLOEXEC on both ends: a successful execve
  // closes the write end unconditionally, while a failed execve writes errno
  // before _exit.
  if (!make_pipe(error_pipe, true)) {
    const int saved = errno;
    ::close(stdout_pipe[0]);
    ::close(stdout_pipe[1]);
    ::close(stderr_pipe[0]);
    ::close(stderr_pipe[1]);
    result.output = "Failed to create pipe for child process startup: " +
                    string(strerror(saved));
    return result;
  }

  vector<string> argv_storage;
  argv_storage.reserve(arguments.size() + 1);
  argv_storage.push_back(resolved);
  for (const string& arg : arguments) argv_storage.push_back(arg);
  vector<char*> argv;
  argv.reserve(argv_storage.size() + 1);
  for (string& arg : argv_storage) argv.push_back(arg.data());
  argv.push_back(nullptr);

  const pid_t pid = ::fork();
  if (pid < 0) {
    const int saved = errno;
    ::close(stdout_pipe[0]);
    ::close(stdout_pipe[1]);
    ::close(stderr_pipe[0]);
    ::close(stderr_pipe[1]);
    ::close(error_pipe[0]);
    ::close(error_pipe[1]);
    result.output = "Failed to launch '" + executable + "': fork failed: " +
                    string(strerror(saved));
    result.exit_code = -1;
    return result;
  }

  if (pid == 0) {
    // Child: only async-signal-safe calls from here to execve.
    ::close(stdout_pipe[0]);
    ::close(stderr_pipe[0]);
    ::close(error_pipe[0]);

    // The read ends of stdout/stderr are ordinary pipes; ensure our copies of
    // any other descriptors do not leak into the child.
    if (::dup2(stdout_pipe[1], STDOUT_FILENO) < 0 ||
        ::dup2(stderr_pipe[1], STDERR_FILENO) < 0) {
      const int err = errno;
      write_all_async_safe(error_pipe[1], &err, sizeof(err));
      ::_exit(127);
    }
    if (stdout_pipe[1] != STDOUT_FILENO) ::close(stdout_pipe[1]);
    if (stderr_pipe[1] != STDERR_FILENO) ::close(stderr_pipe[1]);

    ::execve(resolved.c_str(), argv.data(), environ);
    const int err = errno;
    write_all_async_safe(error_pipe[1], &err, sizeof(err));
    ::_exit(127);
  }

  // Parent.
  ::close(stdout_pipe[1]);
  ::close(stderr_pipe[1]);
  ::close(error_pipe[1]);

  int child_errno = 0;
  size_t received = 0;
  while (received < sizeof(child_errno)) {
    const ssize_t n =
        ::read(error_pipe[0], reinterpret_cast<char*>(&child_errno) + received,
               sizeof(child_errno) - received);
    if (n > 0) {
      received += static_cast<size_t>(n);
    } else if (n < 0 && errno == EINTR) {
      continue;
    } else {
      break;
    }
  }
  ::close(error_pipe[0]);

  if (received == sizeof(child_errno)) {
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    ::close(stdout_pipe[0]);
    ::close(stderr_pipe[0]);
    result.launched = false;
    result.exit_code = -1;
    result.output = "Failed to launch '" + executable +
                    "': " + string(strerror(child_errno));
    return result;
  }

  result.launched = true;
  drain_pipes(stdout_pipe[0], stderr_pipe[0], result.output,
              result.error_output);

  int status = 0;
  pid_t waited = 0;
  do {
    waited = ::waitpid(pid, &status, 0);
  } while (waited < 0 && errno == EINTR);

  if (waited != pid) {
    result.exit_code = -1;
  } else if (WIFEXITED(status)) {
    result.exit_code = WEXITSTATUS(status);
  } else if (WIFSIGNALED(status)) {
    result.exit_code = 128 + WTERMSIG(status);
  } else {
    result.exit_code = -1;
  }
  return result;
}

}  // namespace nirq
