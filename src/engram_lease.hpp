#pragma once
#include "qwen4/engram_streamer.hpp"
namespace qwen4::gpu_detail {
// Runtime owns staging until submission retirement. This guard must outlive the batch.
struct TicketLease {
    engram::EngramStreamer *streamer;
    engram::PrefetchTicket ticket{};
    ~TicketLease() {
        if (ticket.id) {
            try {
                streamer->release(ticket);
            } catch (...) {
            }
        }
    }
};
} // namespace qwen4::gpu_detail
