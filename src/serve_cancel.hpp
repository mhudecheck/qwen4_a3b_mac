#pragma once

#include <cerrno>
#include <cstdint>
#include <limits.h>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace qwen4 {
struct ServeRequestCancelled {};

struct ServeCancellation {
    int fd;
    std::uint64_t request;

    // The HTTP wrapper holds the worker lock until this request's terminal record.
    // A disconnect racing with normal completion may leave one stale packet.
    void check() const {
        if (!request) return;
        for (;;) {
            std::uint64_t cancelled = 0;
            static_assert(sizeof(cancelled) <= PIPE_BUF);
            const auto n = ::read(fd, &cancelled, sizeof(cancelled));
            if (n == sizeof(cancelled)) {
                if (cancelled == request) throw ServeRequestCancelled{};
                continue;
            }
            if (n == 0) throw ServeRequestCancelled{};  // Wrapper closed its control pipe.
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;
            if (n < 0) throw std::system_error(errno, std::generic_category(), "read cancellation pipe");
            throw std::runtime_error("incomplete cancellation record");
        }
    }
};
}
