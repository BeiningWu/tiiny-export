#include "../tiled/block_slots.h"

// A sender owns a ready signal. Each receiver releases its sources in reverse
// tile order and waits for its own outgoing transfers in forward tile order.
namespace tile_sync {
using tiiny::attention::BlockSlots;
using tiiny::sync::wait;

template<unsigned Tile, unsigned Receivers, unsigned Ack, unsigned Step>
TK_DEVICE_INLINE void acknowledge(Context &ctx) {
    constexpr unsigned source      = (Tile + 4 - Step) % 4;
    constexpr unsigned destination = (Tile + Step) % 4;
    if constexpr (Tile < Receivers) {
        tiiny::sync::notify<source, Ack + Tile>(ctx);
    }
    if constexpr (destination < Receivers) {
        wait(Ack + destination);
    }
}

struct ExchangeConfig {
    static constexpr unsigned INHERIT_READY = ~0U;

    unsigned tile      = 0;
    unsigned first     = 0;
    unsigned receivers = 4;
    bool deferred      = false;
    unsigned ready     = INHERIT_READY;

    constexpr unsigned ready_signal() const {
        return ready == INHERIT_READY ? first : ready;
    }
};

template<ExchangeConfig Config>
    requires(Config.tile < 4 && (Config.receivers == 2 || Config.receivers == 4) &&
             Config.first + 4 + Config.receivers <= 512 && Config.ready_signal() + 4 <= 512)
struct Exchange {
    template<unsigned Source>
    static TK_DEVICE_INLINE void ready(Context &ctx) {
        // Streamed scores use 235..238. Only mode 1 has not waited at the launch point.
        if constexpr (Config.tile < Config.receivers) {
            if constexpr (Config.deferred) {
                if (ctx.variableMemSpaces[BlockSlots::StreamMode] == 1) {
                    wait(Config.ready_signal() + Source);
                }
            } else {
                wait(Config.ready_signal() + Source);
            }
        }
    }

    template<unsigned Step>
    static TK_DEVICE_INLINE void receive(Context &ctx) {
        ready<(Config.tile + 4 - Step) % 4>(ctx);
        acknowledge<Config.tile, Config.receivers, Config.first + 4, Step>(ctx);
    }

    static TK_DEVICE_INLINE void run(Context &ctx) {
        ready<Config.tile>(ctx);
        receive<1>(ctx);
        receive<2>(ctx);
        receive<3>(ctx);
    }
};

// Two tiles finish local V copies. Each acknowledges all three peers.
template<unsigned Tile>
TK_DEVICE_INLINE void releaseValue(Context &ctx) {
    if constexpr (Tile < 2) {
        wait(218);
    }
    acknowledge<Tile, 2, 220, 1>(ctx);
    acknowledge<Tile, 2, 220, 2>(ctx);
    acknowledge<Tile, 2, 220, 3>(ctx);
}

} // namespace tile_sync
