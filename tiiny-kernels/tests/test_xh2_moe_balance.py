"""Static contracts and host-side checks for the explicit balanced T256 schedule."""

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest


_ROOT = Path(__file__).resolve().parents[1]


def test_balanced_t256_keeps_fixed_abi(monkeypatch):
    monkeypatch.syspath_prepend(str(_ROOT))
    from tiiny_kernels import SSFP
    from tiiny_kernels.ops.moe import PrefillMoEOp
    from tiiny_kernels.xh2.resources import SmConflict

    control = PrefillMoEOp(256, schedule="grouped", shared_quant=SSFP(4))
    balanced = replace(control, schedule="balanced")
    assert balanced.build().spec == control.spec()
    assert balanced.weight_layouts == control.weight_layouts
    sm = balanced.sm_layout
    assert sm.high_water == control.sm_layout.high_water
    assert sm.end("window.probs") - sm.offset("window.probs") == 128 * 1024
    assert sm.offset("window.counts") == sm.end("window.probs")
    assert sm.end("window.counts") - sm.offset("window.counts") == 512
    assert "window.counts" not in {r.name for r in control.sm_layout.regions}
    assert control.sm_layout.end("window.probs") - control.sm_layout.offset("window.probs") == 64 * 1024
    assert sm.offset("window.probs") == control.sm_layout.offset("window.probs")
    routing = {"window.probs", "window.counts"}
    assert [r for r in sm.regions if r.name not in routing] == [
        r for r in control.sm_layout.regions if r.name not in routing
    ]
    for op, expected in ((control, "false"), (balanced, "true")):
        config = {k: v for _, k, v in op.plan.config.constants}
        assert config["Balanced"] == expected
        assert config["Grouped"] == config["WbOrder"] == "true"
    moved = tuple(replace(r, offset=sm.offset("window.probs")) if r.name == "window.counts" else r for r in sm.regions)
    with pytest.raises(SmConflict):
        replace(sm, regions=moved).validate_lifetimes()
    for kwargs in (dict(shared_quant=SSFP(8)), dict(routed_quant=SSFP(8)), dict(rows=512, stripes=2)):
        with pytest.raises(ValueError, match="balanced"):
            replace(balanced, **kwargs)


def test_exact_work_cut(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("Requires a host C++20 compiler")
    code = r"""
#include "balance.h"
#include <cassert>
#include <random>
using B = tiiny::moe::routed::ExpertBalance;
static_assert(B::work(0) == 0 && B::work(8) == 221 && B::work(9) == 244);
static_assert(B::work(256) > B::work(255));

int main() {
    uint16_t counts[B::EXPERTS]{};
    assert(B::cut(counts) == 0);
    counts[0] = counts[255] = 256;
    assert(B::cut(counts) == 1);
    // An odd number of equal-cost experts leaves the middle one on core 1.
    for (unsigned i = 0; i < B::EXPERTS; ++i) {
        counts[i] = i < 9 ? 8 : 0;
    }
    assert(B::cut(counts) == 4);
    // Every row selects the same eight experts at one end of the ID range.
    // The other extreme evenly distributes the 2,048 assignments.
    for (unsigned i = 0; i < B::EXPERTS; ++i) {
        counts[i] = i < 8 ? 256 : 0;
    }
    assert(B::cut(counts) == 4);
    for (unsigned i = 0; i < B::EXPERTS; ++i) {
        counts[i] = i >= 248 ? 256 : 0;
    }
    assert(B::cut(counts) == 252);
    for (auto &count : counts) {
        count = 8;
    }
    assert(B::cut(counts) == 128);
    std::mt19937 gen(777);
    for (unsigned trial = 0; trial < 500; ++trial) {
        unsigned total = 0;
        for (auto &count : counts) {
            count = gen() % 3 ? 0 : gen() % 257;
            total += B::work(count);
        }
        auto imbalance = [&](unsigned prefix) {
            return 2 * prefix < total ? total - 2 * prefix : 2 * prefix - total;
        };
        unsigned best_prefix = 0, best_cost = total, prefix = 0;
        for (unsigned i = 0; i < B::EXPERTS; ++i) {
            prefix += B::work(counts[i]);
            if (imbalance(prefix) < best_cost) {
                best_prefix = prefix;
                best_cost = imbalance(prefix);
            }
        }
        const auto cut = B::cut(counts);
        assert(cut <= B::EXPERTS);
        unsigned selected = 0;
        for (unsigned i = 0; i < cut; ++i) {
            selected += B::work(counts[i]);
        }
        assert(selected == best_prefix);
    }
}
"""
    main = tmp_path / "balance"
    root = _ROOT / "tiiny_kernels"
    subprocess.run(
        [compiler, "-std=c++20", "-I", root / "xh2/include", "-I", root / "ops/moe", "-x", "c++", "-", "-o", main],
        input=code,
        text=True,
        check=True,
    )
    subprocess.run([main], check=True)
